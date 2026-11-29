"""ThermalBoilerDevice — models a thermal boiler (resistive or heat pump DHW) in the MILP.

This module implements the Device Protocol for a thermal boiler. In legacy mode
(``elec_power_kw``) an electric immersion heater and a heat pump domestic hot water
boiler use the same model: a binary on/off variable per step, a linear temperature
dynamics constraint (rise when on, cooling loss when off), and hard bounds on the
tank temperature, differing only in the COP. With a ``compressor`` the heat output
is fixed and the electric power follows the tank and source temperature, with a
heating ceiling per step.

The module does not import from ``mimirheim.io``. The current tank temperature is passed
as a ``ThermalBoilerInputs`` argument to ``add_constraints``. All solver interactions
go through ``ModelContext.solver``.
"""

import math
from typing import Any

from mimirheim.config.schema import ThermalBoilerConfig
from mimirheim.core.bundle import ThermalBoilerInputs
from mimirheim.core.context import ModelContext

# Specific heat capacity of water: 4186 J/(kg·K) = 4186/3600 Wh/(kg·K).
# One litre of water weighs approximately 1 kg.
# Converting to kWh/(litre·K): 4186 / 3600 / 1000 ≈ 0.001163 kWh/(L·K).
# Used to convert electrical energy input (kWh) to temperature rise (K):
#   ΔT = kWh_thermal / (volume_L × _WATER_THERMAL_CAP_KWH_PER_LITRE_K)
_WATER_THERMAL_CAP_KWH_PER_LITRE_K: float = 4186 / 3600 / 1000  # kWh/(L·K)

# Tolerance in K for comparing a constant step peak with a heating ceiling.
_CEILING_TOL_K: float = 1e-9


def _peak_exceeds(peak_c: float, ceiling_c: float) -> bool:
    """Return True when a constant step peak lies above a heating ceiling.

    Every constant-peak check (the start rule at t=0 and the forced run
    carried over from the previous solve) uses this one comparison, so the
    two can never disagree at the boundary and make the model infeasible.
    """
    return peak_c > ceiling_c + _CEILING_TOL_K


class ThermalBoilerDevice:
    """Models a thermal boiler as a MILP sub-problem.

    Each instance corresponds to one entry in ``config.thermal_boilers``. The
    model builder creates one ``ThermalBoilerDevice`` per named boiler in the
    config, calls ``add_variables`` once, then calls ``add_constraints`` with
    the live tank temperature from the current ``SolveBundle``.

    The device exposes the following solver variables after ``add_variables``:

        _T_tank[t]    — Water temperature at the end of step t, in °C.
        _heater_on[t] — Binary; 1 = heater active during step t, 0 = off.
        _start[t]     — Binary sentinel (only when min_run_steps > 1); 1 if
                        the heater turns on at step t.
        _z[t]         — Compressor mode only, t >= 1 and a non-zero power
                        slope: heater_on[t] * T_tank[t-1], linearised exactly.

    With ``config.compressor`` set, ``_heater_on`` is the compressor's on/off
    state and the electric power depends on the start-of-step temperature and
    the source temperature, and ``_elem_on``/``_elem_kw`` model the element
    (see ``_add_source_constraints``).

    Attributes:
        name: Device name matching the key in ``config.thermal_boilers``.
        config: Static thermal boiler configuration.
    """

    def __init__(self, name: str, config: ThermalBoilerConfig) -> None:
        """Initialise the ThermalBoilerDevice.

        Args:
            name: Device name, matching the key in ``MimirheimConfig.thermal_boilers``.
            config: Validated static configuration for this thermal boiler.
        """
        self.name = name
        self.config = config

        # Solver variables populated by add_variables.
        self._T_tank: dict[int, Any] = {}
        self._heater_on: dict[int, Any] = {}
        # _start[t] = 1 when the heater transitions from off (t-1) to on (t).
        # Only populated when min_run_steps > 1.
        self._start: dict[int, Any] = {}
        # Compressor only: _z[t] = heater_on[t] * T_tank[t-1] for t >= 1.
        self._z: dict[int, Any] = {}
        # Element only: activation binary and continuous electric power.
        self._elem_on: dict[int, Any] = {}
        self._elem_kw: dict[int, Any] = {}
        # Heat-source mode: total electric power expression per step, built
        # in add_constraints.
        self._elec_kw: dict[int, Any] = {}
        # Compressor electric power expression per step (heat-source mode).
        self._comp_kw: dict[int, Any] = {}
        # Standby loss mode only: _shortfall[t] = kelvin below min_temp_c at
        # the end of step t (soft floor). Empty for legacy tanks.
        self._shortfall: dict[int, Any] = {}
        # Upper bound on T_tank in °C used by the heat-source constraints
        # (heat-source mode; set in add_constraints).
        self._upper_c: float | None = None

        self._dt: float = 0.25  # set from ctx in add_variables

    def add_variables(self, ctx: ModelContext) -> None:
        """Declare all MILP variables for this thermal boiler.

        For each time step t in ctx.T:

        - ``_T_tank[t]``: Water temperature at the end of step t, in degrees
          Celsius. Legacy mode: lower bound ``min_temp_c − 5`` (small numerical
          slack below the hard bound, which is enforced as a constraint).
          Standby mode: no fixed lower bound (-1e30), because a large draw can
          take the tank far below the floor. Upper bound in both modes:
          ``setpoint_c + 5`` (slack above the setpoint, which is enforced as a
          constraint in ``add_constraints``).

        - ``_shortfall[t]`` (standby mode only): kelvin below ``min_temp_c`` at
          the end of step t, >= 0. Makes the floor soft.

        - ``_heater_on[t]``: Binary variable. 1 = the heating element or heat
          pump compressor is active during step t. 0 = off. The on/off state
          determines the thermal power added to the tank at this step.

        If ``config.min_run_steps > 1``, for each t from 1 to T−1:

        - ``_start[t]``: Binary sentinel. Set to 1 by the solver when the
          heater transitions from off to on (heater_on[t]=1, heater_on[t-1]=0).
          Used by the minimum run constraint to enforce that once started, the
          heater stays on for at least ``min_run_steps`` consecutive steps.
          Not created for t=0 (no previous step to compare) or when the minimum
          run length is 0 or 1 (no minimum run to enforce).

        Args:
            ctx: The current solve context. Variables are registered on
                ``ctx.solver``.
        """
        self._dt = ctx.dt
        cfg = self.config

        standby = cfg.standby_loss_kw_per_k_value() is not None
        for t in ctx.T:
            if cfg.uses_heat_sources():
                # T_tank[t] in °C, heat-source mode. No fixed upper bound: a tank
                # left hot by other heating may start above every limit and
                # cools passively; add_constraints adds the upper bound once the
                # starting temperature is known. The lower bound exists only
                # where the compressor's exact product z = on * T[t-1] needs it
                # (min_temp_c - 5); an element-only tank with standby loss has
                # none, like a legacy standby tank. See IMPLEMENTATION_DETAILS.md
                # §8, subsections "Thermal boiler heat sources" and "Heat
                # sources with standby loss".
                # The compressor's bound is set in add_constraints, where the
                # measured start temperature is known (a tank measured colder
                # than min_temp_c - 5 must be able to climb).
                lb = cfg.tank_min_temp_bound_c() if cfg.compressor is not None and not standby else -1e30
                self._T_tank[t] = ctx.solver.add_var(lb=lb)
            elif standby:
                # T_tank[t] in °C, standby mode. No fixed lower bound: a large
                # draw can take the tank well below the floor, which the soft
                # floor below measures instead of forbidding.
                self._T_tank[t] = ctx.solver.add_var(lb=-1e30, ub=cfg.setpoint_c + 5.0)
            else:
                # T_tank[t]: tank temperature at the end of step t.
                # A small slack on the bounds (±5°C) keeps the LP feasible under
                # minor numerical noise while the real bounds are handled as
                # explicit solver constraints in add_constraints.
                self._T_tank[t] = ctx.solver.add_var(
                    lb=cfg.min_temp_c - 5.0,
                    ub=cfg.setpoint_c + 5.0,
                )

            if standby:
                # shortfall[t]: kelvin the tank is below min_temp_c at the end
                # of step t; zero whenever the floor holds (both heat modes).
                # See IMPLEMENTATION_DETAILS.md §8, subsection "Soft tank floor".
                self._shortfall[t] = ctx.solver.add_var(lb=0.0)

            if not cfg.uses_heat_sources() or cfg.compressor is not None:
                # heater_on[t]: binary on/off for the legacy heater or the
                # compressor (1 = runs the full step).
                self._heater_on[t] = ctx.solver.add_var(lb=0.0, ub=1.0, integer=True)

            if cfg.element is not None:
                # elem_on[t]: binary, 1 = the element may heat in step t. Only
                # needed to keep it out of compressor steps and to switch its
                # heating ceiling on and off.
                self._elem_on[t] = ctx.solver.add_var(lb=0.0, ub=1.0, integer=True)
                # elem_kw[t]: element electric (and heat) power in kW, any value
                # up to the rating, so it can stop exactly at a target.
                self._elem_kw[t] = ctx.solver.add_var(lb=0.0, ub=cfg.element.power_kw)

            if cfg.compressor is not None and t >= 1 and cfg.compressor.curve_slope_kw_per_k() != 0.0:
                # z[t]: heater_on[t] * T_tank[t-1], in °C when on and 0 when off.
                # Needed because the compressor's electric power depends on the
                # start-of-step temperature only while it runs; bounds are set
                # by the exact linearisation in add_constraints.
                self._z[t] = ctx.solver.add_var(lb=-1e30)

        if cfg.min_run_steps > 1:
            # start[t] sentinels: needed to detect on-transitions and enforce
            # the minimum consecutive run length.
            for t in range(1, len(ctx.T)):
                self._start[t] = ctx.solver.add_var(lb=0.0, ub=1.0, integer=True)

    def add_constraints(self, ctx: ModelContext, inputs: ThermalBoilerInputs) -> None:
        """Add all MILP constraints for this thermal boiler.

        Legacy mode adds, per step: the temperature dynamics equation
        (``T_tank[t] = T_tank[t-1] - cool_per_step + heat_rise_per_step *
        heater_on[t]``, with ``inputs.current_temp_c`` as the initial condition
        at ``t=0``) and hard bounds (``min_temp_c <= T_tank[t] <= setpoint_c``,
        enforced as explicit constraints because the dynamics can otherwise
        push past tightened variable bounds). Standby mode replaces these with
        the standby-loss dynamics, the per-step draw, a soft floor and the
        hard setpoint cap (see ``_add_standby_constraints``). Both modes add,
        when ``min_run_steps > 1``, the minimum run-time constraint. See
        IMPLEMENTATION_DETAILS.md §8, subsections "Thermal boiler and DHW tank
        dynamics" and "Soft tank floor".

        Args:
            ctx: The current solve context.
            inputs: Live readings for this boiler. ``current_temp_c`` is the
                initial tank temperature for the first step; ``draw_kw`` the
                per-step draw for a tank that uses a draw forecast.

        Raises:
            ValueError: If the tank uses a draw forecast and ``inputs.draw_kw``
                is missing.
        """
        cfg = self.config
        if cfg.uses_heat_sources():
            self._add_source_constraints(ctx, inputs)
            if cfg.compressor is not None:
                self._add_min_run_constraints(ctx)
                self._add_run_carry_over(ctx, inputs)
            return
        if cfg.standby_loss_kw_per_k_value() is not None:
            self._add_standby_constraints(ctx, inputs)
            self._add_min_run_constraints(ctx)
            return

        # Thermal parameters derived from static config (plain floats, not
        # solver variables): cool_per_step is the unconditional temperature
        # drop per step when off (insulation losses plus hot water draws);
        # heat_rise_per_step is the rise per step when on (elec_power_kw *
        # cop * dt / thermal_cap_kwh_per_k — cop=1.0 for resistive elements,
        # >1 for heat pumps).
        thermal_cap_kwh_per_k = cfg.volume_liters * _WATER_THERMAL_CAP_KWH_PER_LITRE_K
        cool_per_step = cfg.cooling_rate_k_per_hour * ctx.dt
        heat_rise_per_step = cfg.elec_power_kw * cfg.effective_cop() * ctx.dt / thermal_cap_kwh_per_k

        for t in ctx.T:
            # prior_temp: inputs.current_temp_c at t=0, else the previous
            # step's solver variable.
            prior_temp: Any = inputs.current_temp_c if t == 0 else self._T_tank[t - 1]
            ctx.solver.add_constraint(
                self._T_tank[t]
                == prior_temp - cool_per_step + heat_rise_per_step * self._heater_on[t]
            )

            # Hard temperature bounds as explicit constraints, not variable
            # bounds — the dynamics can otherwise push past a tightened bound.
            ctx.solver.add_constraint(self._T_tank[t] >= cfg.min_temp_c)
            ctx.solver.add_constraint(self._T_tank[t] <= cfg.setpoint_c)

        self._add_min_run_constraints(ctx)

    def _add_standby_constraints(self, ctx: ModelContext, inputs: ThermalBoilerInputs) -> None:
        """Add standby-mode dynamics, the soft floor and the setpoint cap.

        Per step, the tank gains the heater's heat and loses the standby loss
        (proportional to its temperature above the room) and the forecast
        draw:

            T[t] = T[t-1] + (P_heat * on[t] - L * (T[t-1] - T_room) - draw[t]) * dt / cap

        The loss uses the start-of-step temperature, so the equation stays
        linear. The floor is soft: ``T[t] >= min_temp_c - shortfall[t]``.
        See IMPLEMENTATION_DETAILS.md §8, subsections "Thermal boiler and DHW
        tank dynamics" and "Soft tank floor".

        Args:
            ctx: The current solve context.
            inputs: Live readings: ``current_temp_c`` and, with a draw
                forecast, ``draw_kw`` per step.

        Raises:
            ValueError: If the tank uses a draw forecast and ``draw_kw`` is
                missing.
        """
        cfg = self.config
        if cfg.use_draw_forecast and inputs.draw_kw is None:
            raise ValueError(
                f"Thermal boiler {self.name!r} uses a draw forecast but the bundle has no draw_kw."
            )
        loss_kw_per_k = cfg.standby_loss_kw_per_k_value()
        assert loss_kw_per_k is not None and cfg.ambient_temp_c is not None
        thermal_cap_kwh_per_k = cfg.volume_liters * _WATER_THERMAL_CAP_KWH_PER_LITRE_K
        # k_per_kwh: temperature change in K per kWh of heat added or removed.
        k_per_kwh = 1.0 / thermal_cap_kwh_per_k
        heat_kw = cfg.elec_power_kw * cfg.effective_cop()

        for t in ctx.T:
            prior: Any = inputs.current_temp_c if t == 0 else self._T_tank[t - 1]
            # Draws only for tanks that use the forecast; a bundle may carry
            # draw_kw for a tank whose forecast has since been switched off.
            draw_kw = inputs.draw_kw[t] if cfg.use_draw_forecast and inputs.draw_kw is not None else 0.0
            # Tank temperature after heating, standby loss and draw in step t.
            ctx.solver.add_constraint(
                self._T_tank[t]
                == prior
                + (
                    heat_kw * self._heater_on[t]
                    - loss_kw_per_k * (prior - cfg.ambient_temp_c)
                    - draw_kw
                )
                * ctx.dt
                * k_per_kwh
            )
            # Soft floor: shortfall[t] covers any dip below min_temp_c.
            ctx.solver.add_constraint(self._T_tank[t] >= cfg.min_temp_c - self._shortfall[t])
            # Hard cap at the setpoint, as in legacy mode.
            ctx.solver.add_constraint(self._T_tank[t] <= cfg.setpoint_c)

    def floor_shortfall_kh(self, ctx: ModelContext) -> Any | None:
        """Total time-weighted dip below ``min_temp_c``, in K·h, or None for legacy tanks.

        Args:
            ctx: The current solve context.

        Returns:
            Solver expression ``sum(shortfall[t] * dt)``, or None when the
            tank has a hard floor (legacy cooling-rate mode).
        """
        if not self._shortfall:
            return None
        total: Any = 0.0
        for t in ctx.T:
            total = total + self._shortfall[t] * ctx.dt
        return total

    def _add_min_run_constraints(self, ctx: ModelContext) -> None:
        """Add the minimum run-length constraints on ``_heater_on``."""
        cfg = self.config
        # Minimum run length (e.g. a compressor that must run in blocks). See
        # IMPLEMENTATION_DETAILS.md §8, subsection "Thermal boiler and DHW
        # tank dynamics", for the start-sentinel mechanism.
        if cfg.min_run_steps > 1:
            for t in range(1, len(ctx.T)):
                ctx.solver.add_constraint(
                    self._start[t] >= self._heater_on[t] - self._heater_on[t - 1]
                )
                ctx.solver.add_constraint(self._start[t] <= self._heater_on[t])

                for tau in range(1, cfg.min_run_steps):
                    if t + tau < len(ctx.T):
                        ctx.solver.add_constraint(
                            self._heater_on[t + tau] >= self._start[t]
                        )

    def _add_run_carry_over(self, ctx: ModelContext, inputs: ThermalBoilerInputs) -> None:
        """Carry the compressor's minimum run across the start of the horizon.

        ``_start[t]`` only exists for ``t >= 1``, so without this a run could
        start or stop at t=0 regardless of ``min_run_steps``. With
        ``inputs.current_run_minutes`` known:

        - 0 (off before the solve): running at t=0 is a start and must last
          ``min_run_steps`` steps, truncated at the horizon end.
        - Above 0 and short of the minimum: the leading steps covering the
          remaining minutes are forced on, but only while the step peak stays
          at or below the heating ceiling, because the appliance stops at its
          limit whatever its minimum run.
        - At or past the minimum: the compressor may stop at once, and staying
          on is a continuation, not a new start.

        ``None`` (unknown) adds nothing, which keeps the behaviour of tanks
        without this input. See IMPLEMENTATION_DETAILS.md §8, subsection
        "Thermal boiler heat sources".

        Args:
            ctx: The current solve context.
            inputs: Live readings; ``current_run_minutes`` and ``current_temp_c``.
        """
        cfg = self.config
        comp = cfg.compressor
        run_minutes = inputs.current_run_minutes
        if comp is None or cfg.min_run_steps <= 1 or run_minutes is None:
            return
        steps = len(ctx.T)
        on = self._heater_on
        if run_minutes == 0.0:
            # A start at t=0 propagates like start[t] does for later steps.
            for tau in range(1, min(cfg.min_run_steps, steps)):
                ctx.solver.add_constraint(on[tau] >= on[0])
            return

        step_minutes = ctx.dt * 60.0
        remaining_minutes = cfg.min_run_steps * step_minutes - run_minutes
        if remaining_minutes <= 0.0:
            return
        forced = min(math.ceil(remaining_minutes / step_minutes - 1e-9), steps)
        # While forced on (and the element excluded) the trajectory is fixed:
        # each step adds rise and loses the step's loss (the cooling rate, or
        # standby loss and draw from the tank equation), so the peak of step t
        # is T[t-1] + rise. Force only the steps before the first peak above
        # the ceiling.
        thermal_cap_kwh_per_k = cfg.volume_liters * _WATER_THERMAL_CAP_KWH_PER_LITRE_K
        rise = comp.heat_output_kw * ctx.dt / thermal_cap_kwh_per_k
        ceiling = min(comp.max_temp_c, cfg.setpoint_c)
        temp = self._model_start_temp_c(inputs)
        for t in range(forced):
            if _peak_exceeds(temp + rise, ceiling):
                break
            # on[t]: forced on, the run started before this solve.
            ctx.solver.add_constraint(on[t] == 1)
            temp = temp + rise - float(self._loss_k(ctx, t, temp, inputs))

    def _add_source_constraints(self, ctx: ModelContext, inputs: ThermalBoilerInputs) -> None:
        """Add dynamics, bounds, heating ceilings and electric power for a heat-source tank.

        Within a step, heat is added first and the loss is removed
        afterwards, so the highest temperature in step t is
        ``T_tank[t-1] + heat * dt / cap`` and the lowest is the lower
        endpoint. The loss is the cooling rate, or with standby loss
        ``L * (T[t-1] - T_room) + draw[t]`` (kW) over the step; the floor is
        hard with the cooling rate and soft with standby loss. See
        IMPLEMENTATION_DETAILS.md §8, subsections "Thermal boiler heat
        sources" and "Heat sources with standby loss".

        Args:
            ctx: The current solve context.
            inputs: Live readings. ``current_temp_c`` is the starting
                temperature; ``source_temp_c`` (None means the reference
                temperature) shifts the compressor's electric power;
                ``draw_kw`` the per-step draw for a tank that uses a draw
                forecast.

        Raises:
            ValueError: If the tank uses a draw forecast and ``draw_kw`` is
                missing.
        """
        cfg = self.config
        comp = cfg.compressor
        elem = cfg.element
        thermal_cap_kwh_per_k = cfg.volume_liters * _WATER_THERMAL_CAP_KWH_PER_LITRE_K
        t0 = self._model_start_temp_c(inputs)
        loss_kw_per_k = cfg.standby_loss_kw_per_k_value()
        standby = loss_kw_per_k is not None
        if cfg.use_draw_forecast and inputs.draw_kw is None:
            raise ValueError(f"Thermal boiler {self.name!r} uses a draw forecast but the bundle has no draw_kw.")
        # k_per_kw: temperature gain in K over one step per kW of heat.
        k_per_kw = ctx.dt / thermal_cap_kwh_per_k
        # lower, upper: bounds on every T_tank[t] in °C used by the exact
        # compressor product and the ceilings. A heated step ends at or below
        # its source's effective ceiling, so the tank never exceeds
        # max(tank_heating_ceiling_c(), start) unless the room warms it; the
        # tight bound keeps the product and the peak big-M strong. See
        # IMPLEMENTATION_DETAILS.md §8, subsections "Thermal boiler heat
        # sources" and "Heat sources with standby loss".
        ceiling = cfg.tank_heating_ceiling_c()
        if standby and comp is None:
            assert loss_kw_per_k is not None and cfg.ambient_temp_c is not None
            # Element only: no lower bound is needed, and a room above the
            # tank warms it towards the room; a * (one step of element heat)
            # covers the heated step that ends there.
            lower = -1e30
            upper = max(ceiling, t0, cfg.ambient_temp_c) + (
                loss_kw_per_k * k_per_kw * elem.power_kw * k_per_kw if elem is not None else 0.0
            )
        elif standby:
            # Compressor: the floor is soft down to tank_min_temp_bound_c();
            # the start is clamped to it and validation keeps the room at or
            # below it, so passive warming never lifts the tank.
            lower = cfg.tank_min_temp_bound_c()
            upper = max(ceiling, t0)
        else:
            lower = cfg.min_temp_c
            upper = max(ceiling, t0)
        self._upper_c = upper

        for t in ctx.T:
            prior: Any = t0 if t == 0 else self._T_tank[t - 1]
            heat_k: Any = 0.0
            elec_kw: Any = 0.0
            if comp is not None:
                heat_k = heat_k + comp.heat_output_kw * k_per_kw * self._heater_on[t]
                self._comp_kw[t] = self._add_compressor_step(ctx, t, prior, inputs, lower, upper)
                elec_kw = elec_kw + self._comp_kw[t]
            if elem is not None:
                heat_k = heat_k + k_per_kw * self._elem_kw[t]
                elec_kw = elec_kw + self._elem_kw[t]
                self._add_element_step(ctx, t, prior, lower, upper, k_per_kw)
            if comp is not None and elem is not None:
                # One source per step: the element never runs during a
                # compressor step.
                ctx.solver.add_constraint(self._heater_on[t] + self._elem_on[t] <= 1)
            self._elec_kw[t] = elec_kw

            # Tank temperature after heating and the loss in step t.
            ctx.solver.add_constraint(self._T_tank[t] == prior + heat_k - self._loss_k(ctx, t, prior, inputs))
            if standby:
                # Soft floor: shortfall[t] covers any dip below min_temp_c.
                ctx.solver.add_constraint(self._T_tank[t] >= cfg.min_temp_c - self._shortfall[t])
                if comp is not None:
                    # Lowest temperature the compressor's exact product allows
                    # (min_temp_c - 5); see
                    # IMPLEMENTATION_DETAILS.md §8, "Heat sources with standby loss".
                    ctx.solver.add_constraint(self._T_tank[t] >= lower)
            else:
                # Hard floor, as in legacy mode.
                ctx.solver.add_constraint(self._T_tank[t] >= lower)
            # Upper bound: follows from the ceilings and keeps the linearisation exact.
            ctx.solver.add_constraint(self._T_tank[t] <= upper)

    def _model_start_temp_c(self, inputs: ThermalBoilerInputs) -> float:
        """Start temperature the model uses, in °C.

        A compressor tank with standby loss measured below
        ``tank_min_temp_bound_c()`` starts at that bound: below it the
        compressor's power line is outside its validated range and could
        turn negative. Every other tank starts at the measurement.

        Args:
            inputs: Live readings; ``current_temp_c`` is the measurement.

        Returns:
            The start temperature in °C.
        """
        cfg = self.config
        if cfg.compressor is not None and cfg.standby_loss_kw_per_k_value() is not None:
            return max(inputs.current_temp_c, cfg.tank_min_temp_bound_c())
        return inputs.current_temp_c

    def _loss_k(self, ctx: ModelContext, t: int, prior: Any, inputs: ThermalBoilerInputs) -> Any:
        """Temperature lost in step t, in K: the cooling rate, or standby loss plus draw.

        Args:
            ctx: The current solve context.
            t: The step.
            prior: Start-of-step temperature (constant or solver variable).
            inputs: Live readings; ``draw_kw`` with a draw forecast.

        Returns:
            A float or solver expression in kelvin.
        """
        cfg = self.config
        loss_kw_per_k = cfg.standby_loss_kw_per_k_value()
        if loss_kw_per_k is None:
            return cfg.cooling_rate_k_per_hour * ctx.dt
        assert cfg.ambient_temp_c is not None
        draw_kw = inputs.draw_kw[t] if cfg.use_draw_forecast and inputs.draw_kw is not None else 0.0
        k_per_kw = ctx.dt / (cfg.volume_liters * _WATER_THERMAL_CAP_KWH_PER_LITRE_K)
        return (loss_kw_per_k * (prior - cfg.ambient_temp_c) + draw_kw) * k_per_kw

    def _add_compressor_step(
        self, ctx: ModelContext, t: int, prior: Any, inputs: ThermalBoilerInputs, lower: float, upper: float
    ) -> Any:
        """Add the compressor's heating ceiling for step t and return its electric power.

        Args:
            ctx: The current solve context.
            t: Zero-based time step index.
            prior: Start-of-step tank temperature: the measured constant at
                t=0, otherwise ``T_tank[t-1]``.
            inputs: Live readings (source temperature).
            lower: Lower bound on ``T_tank`` in °C.
            upper: Upper bound on ``T_tank`` in °C.

        Returns:
            Solver expression for the compressor's electric power in kW.
        """
        cfg = self.config
        comp = cfg.compressor
        assert comp is not None
        on = self._heater_on[t]
        # rise: temperature gain in K over one step of compressor operation.
        rise = comp.heat_output_kw * ctx.dt / (cfg.volume_liters * _WATER_THERMAL_CAP_KWH_PER_LITRE_K)
        # ceiling: highest temperature compressor heating may reach within a
        # step, in °C. The setpoint is the heating target; the limit is physical.
        ceiling = min(comp.max_temp_c, cfg.setpoint_c)

        if t == 0:
            # Start-of-step temperature is a measured constant: running is
            # allowed only when the step peak stays at or below the ceiling,
            # and the power is exact without linearisation. The temperature
            # is clamped to the validated range, where the power is positive.
            if _peak_exceeds(prior + rise, ceiling):
                ctx.solver.add_constraint(on == 0)
            t0_clamped = min(max(prior, cfg.tank_min_temp_bound_c()), cfg.tank_max_temp_c())
            return comp.elec_kw(t0_clamped, inputs.source_temp_c) * on

        # Peak ceiling: T_tank[t-1] + rise <= ceiling while on. When off, the
        # big-M term (the largest possible excess) relaxes it, so a hot tank
        # can still cool passively.
        big_m = max(0.0, upper + rise - ceiling)
        ctx.solver.add_constraint(prior + rise <= ceiling + big_m * (1 - on))

        # Electric power while running at tank temperature T:
        #   elec_kw(T) = intercept + slope * T, with the source shift folded in.
        intercept = comp.elec_kw(0.0, inputs.source_temp_c)
        if t not in self._z:
            # slope == 0: the power does not depend on the tank temperature.
            return intercept * on
        z = self._z[t]
        # Exact linearisation of z = on * T_tank[t-1] for a binary on and
        # T_tank[t-1] in [lower, upper]: on = 0 forces z = 0, on = 1 forces
        # z = T_tank[t-1]. See IMPLEMENTATION_DETAILS.md §8, subsection
        # "Thermal boiler heat sources".
        ctx.solver.add_constraint(z >= lower * on)
        ctx.solver.add_constraint(z <= upper * on)
        ctx.solver.add_constraint(z >= prior - upper * (1 - on))
        ctx.solver.add_constraint(z <= prior - lower * (1 - on))
        return intercept * on + comp.curve_slope_kw_per_k() * z

    def _add_element_step(
        self, ctx: ModelContext, t: int, prior: Any, lower: float, upper: float, k_per_kw: float
    ) -> None:
        """Add the element's activation link and heating ceiling for step t.

        Args:
            ctx: The current solve context.
            t: Zero-based time step index.
            prior: Start-of-step tank temperature (constant at t=0).
            lower: Lower bound on ``T_tank`` in °C.
            upper: Upper bound on ``T_tank`` in °C.
            k_per_kw: Temperature gain in K over one step per kW of heat.
        """
        cfg = self.config
        elem = cfg.element
        assert elem is not None
        elem_on = self._elem_on[t]
        elem_kw = self._elem_kw[t]
        # The element only delivers power while active.
        ctx.solver.add_constraint(elem_kw <= elem.power_kw * elem_on)
        # ceiling: highest temperature element heating may reach within a
        # step, in °C. The setpoint is the heating target; the limit is physical.
        ceiling = min(elem.max_temp_c, cfg.setpoint_c)
        # Peak ceiling: T_tank[t-1] + elem_kw * dt / cap <= ceiling while
        # active. When inactive elem_kw is 0 and big-M is the largest possible
        # excess of the previous temperature, so a hot tank cools passively.
        big_m = max(0.0, upper - ceiling)
        ctx.solver.add_constraint(prior + k_per_kw * elem_kw <= ceiling + big_m * (1 - elem_on))

    def planned_temp_c(self, ctx: ModelContext, t: int) -> float:
        """Planned tank temperature at the end of step t after a solve, in °C.

        Args:
            ctx: The solved model context.
            t: Zero-based time step index.

        Returns:
            The solved value of ``_T_tank[t]`` in degrees Celsius.
        """
        return float(ctx.solver.var_value(self._T_tank[t]))

    def active_source(self, ctx: ModelContext, t: int) -> str:
        """Heat source running in step t after a solve.

        Args:
            ctx: The solved model context.
            t: Zero-based time step index.

        Returns:
            ``"heater"`` (legacy boiler on), ``"compressor"``, ``"element"``
            (only while it delivers power), or ``"off"``.
        """
        cfg = self.config
        if t in self._heater_on and round(ctx.solver.var_value(self._heater_on[t])) == 1:
            return "compressor" if cfg.uses_heat_sources() else "heater"
        if t in self._elem_kw and ctx.solver.var_value(self._elem_kw[t]) > 1e-6:
            return "element"
        return "off"

    def net_power(self, t: int) -> Any:
        """Net AC power drawn from the home bus at step t, in kW.

        The boiler draws ``elec_power_kw`` from the AC bus when active and
        zero when off. The sign follows the Device Protocol convention:
        positive = producing power (injection), negative = consuming power
        (draw). A heater is always a consumer, so net_power is always <= 0.

        The return value is a solver expression because ``_heater_on[t]`` is a
        solver variable. The expression evaluates to exactly ``-elec_power_kw``
        when ``heater_on[t]=1`` and to 0 when ``heater_on[t]=0``.

        With heat sources, the draw is the compressor's electric power at the
        start-of-step tank temperature plus the element power (see
        ``_add_source_constraints``).

        Args:
            t: Zero-based time step index.

        Returns:
            Solver expression for ``−elec_power_kw × heater_on[t]``, or the
            negated heat-source power expression.
        """
        if self.config.uses_heat_sources():
            return -self._elec_kw[t]
        return -self.config.elec_power_kw * self._heater_on[t]

    def objective_terms(self, t: int) -> list[Any]:
        """Return objective cost terms for time step t.

        The only optional cost term is the wear (cycling) cost, which penalises
        electrical consumption to discourage unnecessary short cycles. For
        resistive elements, ``wear_cost_eur_per_kwh`` should be 0.0. For heat
        pump compressors, a small positive value (e.g. 0.01 EUR/kWh) adds an
        energy-cost-independent penalty on top of the minimum run constraint.

        When ``wear_cost_eur_per_kwh`` is zero (the default), this method
        returns an empty list and contributes nothing to the objective. With
        heat sources the penalty applies to the compressor's electric power
        only; an element-only tank has no wear term. Legacy tanks are
        unchanged.

        Args:
            t: Zero-based time step index.

        Returns:
            List containing zero or one solver expressions.
        """
        if self.config.wear_cost_eur_per_kwh <= 0.0:
            return []
        if self.config.uses_heat_sources():
            # Wear applies to the compressor only; an element has no
            # compressor to wear out.
            if self.config.compressor is None:
                return []
            return [self.config.wear_cost_eur_per_kwh * self._comp_kw[t] * self._dt]
        return [
            self.config.wear_cost_eur_per_kwh
            * self.config.elec_power_kw
            * self._heater_on[t]
            * self._dt
        ]

    def _terminal_cop(self) -> float:
        """COP used to convert stored heat into the electricity it would cost.

        With a compressor this is its COP at the setpoint and the reference
        source temperature, the rate at which it would replace the heat.
        An element-only tank uses 1.0; a legacy tank its ``cop``.
        """
        comp = self.config.compressor
        if comp is not None:
            return comp.heat_output_kw / comp.elec_kw(self.config.setpoint_c)
        if self.config.element is not None:
            return 1.0
        return self.config.effective_cop()

    def terminal_soc_var(self, ctx: ModelContext) -> Any | None:
        """Return a solver expression proportional to the thermal energy stored at T-1.

        The terminal value mechanism in ``ObjectiveBuilder`` multiplies the
        returned expression by ``−avg_import_price / dt``, creating a reward
        for leaving the tank warm at the end of the horizon.

        The expression represents the equivalent electrical kWh stored above the
        minimum temperature at the last step:

            (T_tank[T−1] − min_temp_c) × thermal_cap_kwh_per_k / cop

        Dividing by COP converts thermal kWh to electrical kWh equivalent,
        so the terminal value uses the same units as battery SOC (kWh_electric).
        This ensures an equal average import price coefficient applies to all
        storage devices regardless of their COP.

        Without this terminal value, the solver would drain the tank to
        ``min_temp_c`` at the end of the horizon (free heat storage is treated
        as worthless in a finite-horizon model). With the terminal value, the
        solver preserves tank temperature when the expected refill cost exceeds
        the export price.

        Args:
            ctx: The current solve context. Used to identify the last step.

        Returns:
            Solver expression in kWh_electric, or None if add_variables has
            not been called yet.
        """
        if ctx.T[-1] not in self._T_tank:
            return None
        thermal_cap = self.config.volume_liters * _WATER_THERMAL_CAP_KWH_PER_LITRE_K
        # (T_tank[T-1] - min_temp_c) gives the temperature surplus above the floor,
        # in K. Multiplying by thermal_cap converts to kWh_thermal. Dividing by cop
        # converts to the equivalent kWh_electric needed to produce that heat.
        factor = thermal_cap / self._terminal_cop()
        return (self._T_tank[ctx.T[-1]] - self.config.min_temp_c) * factor
