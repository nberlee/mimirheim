# 8. MIP model design: device contract, split variables, piecewise efficiency, and objective builder

## ModelContext

`ModelContext` is a short-lived container created once per solve in `build_and_solve()` and threaded through every model-building call. It holds the three things every device and the objective builder need without being passed as individual arguments:

```python
# mimirheim/core/context.py
from mimirheim.core.solver_backend import SolverBackend

class ModelContext:
    def __init__(self, solver: SolverBackend, horizon: int, dt: float) -> None:
        self.solver = solver     # the live solver instance — devices add variables and constraints here
        self.T = range(horizon)  # time index; len(T) == len(bundle.horizon_prices)
        self.dt = dt             # time step duration in hours (0.25 for quarter-hourly)
```

`ModelContext` does **not** carry `SolveBundle` or `MimirheimConfig`. Those are passed explicitly where needed so that the data flow stays visible at each call site. Devices receive their slice of the bundle via `add_constraints(ctx, inputs)` and read their config from `self.config` (set at construction per §6).

`dt` is always `0.25` (15 minutes). The horizon length $H$ is variable — it equals the number of 15-minute steps between `solve_start` and `horizon_end` as computed by `compute_horizon_steps()`. The time step duration is fixed regardless of horizon length.

## Device method contract

Every device class in `mimirheim/devices/` must implement four methods. The model builder calls them in order without knowing the device type:

```python
class Device(Protocol):
    name: str

    def add_variables(self, ctx: ModelContext) -> None:
        """Declare all MIP variables owned by this device."""

    def add_constraints(self, ctx: ModelContext, inputs: DeviceInputs) -> None:
        """Add physics constraints. inputs carries the validated MQTT state for this device."""

    def net_power(self, t: int) -> LinExpr:
        """Return the net power expression at step t. Positive = producing, negative = consuming.
        Used by the system power balance constraint."""

    def objective_terms(self, t: int) -> LinExpr:
        """Return any cost or penalty terms this device contributes to the objective at step t.
        For most devices this is zero. Battery and EV return a wear cost."""
```

`DeviceInputs` is a union of the per-device input models from `SolveBundle` — the model builder slices the bundle and passes the relevant piece to each device.

`LinExpr` is the solver expression type produced when device variables are combined arithmetically (e.g. `self.charge_seg[t, 0] + self.charge_seg[t, 1]`). It is whatever type `SolverBackend.add_var()` returns when added together. Device code must only return expressions formed from its own variables — never raw numeric values, and never variables belonging to another device.

## Grid device

`Grid` is architecturally different from other devices. There is exactly one instance per solve (config has a single `grid:` section, not a named map), and its variables are the primary economic variables that `ObjectiveBuilder` references directly.

```python
# mimirheim/devices/grid.py
class Grid:
    def __init__(self, config: GridConfig) -> None: ...

    def add_variables(self, ctx: ModelContext) -> None:
        # declares import_[t], export_[t], and _grid_dir[t] for each t in ctx.T
        # import_[t] and export_[t] bounds come from config.import_limit_kw / export_limit_kw
        # _grid_dir[t] is a binary: 0 = import step, 1 = export step

    def add_constraints(self, ctx: ModelContext, inputs: None) -> None:
        # Big-M constraints couple the direction binary to the flow variables:
        # import_[t] <= import_limit_kw * (1 - _grid_dir[t])   # zero on export steps
        # export_[t] <= export_limit_kw *       _grid_dir[t]    # zero on import steps

    def net_power(self, t: int) -> LinExpr:
        return self.import_[t] - self.export_[t]   # positive = net import

    def objective_terms(self, t: int) -> LinExpr:
        return 0   # economics are handled by ObjectiveBuilder, not Grid itself
```

`Grid` receives `inputs=None` because it has no MQTT state — its physical constraints come entirely from config. `ObjectiveBuilder` holds a reference to the `Grid` instance so it can access `grid.import_[t]` and `grid.export_[t]` directly. No other component references Grid variables.

**Preventing simultaneous import and export** — a physical grid connection cannot carry power in both directions at the same time step. A single binary `_grid_dir[t]` per step encodes the allowed direction. One binary (rather than two) is sufficient because the two Big-M constraints above already enforce mutual exclusion: when `_grid_dir[t] = 0`, export is forced to zero; when `_grid_dir[t] = 1`, import is forced to zero. A separate mutual-exclusion constraint is not needed. This adds T binary variables, exactly half the count of a two-sentinel formulation.

## Split charge/discharge variables

Battery and EV use two non-negative variables per time step rather than one signed variable:

```
charge[t]    ∈ [0, max_charge_kw]
discharge[t] ∈ [0, max_discharge_kw]
net_power[t]  = discharge[t] - charge[t]
```

A single signed variable would require one efficiency constant and cannot model asymmetric charge/discharge losses. The split enables per-direction efficiency and piecewise efficiency segments (see below).

**Preventing simultaneous charge and discharge** — without a guard the solver can charge and discharge at the same time to exploit any efficiency spread as free energy. Prevent this with a binary `mode[t]` variable and Big-M constraints:

```
mode[t] ∈ {0, 1}          (1 = charging, 0 = discharging)
charge[t]    ≤ max_charge_kw    × mode[t]
discharge[t] ≤ max_discharge_kw × (1 − mode[t])
```

This adds one binary per time step. The guard is always applied unconditionally — the solver always enforces that a device cannot charge and discharge simultaneously. This is a mathematical necessity, not a hardware setting: without the guard the LP can exploit any efficiency spread as free energy, producing a physically meaningless solution.

## Anti-roundtrip direction binary

With two or more batteries (or two or more EV chargers), each device's own `mode[t]` binary (see above) only rules out that device charging and discharging in the same step — it says nothing about two different devices choosing opposite directions in the same step (one charges while another discharges). Because each device's efficiency and wear cost is paid independently, such a roundtrip always delivers less net stored energy than the alternative (both idle, or only one charging). The objective's efficiency and wear terms already penalise this economically, but under edge-case numeric conditions (e.g. a degenerate LP where several solutions tie on cost) the solver can still produce a roundtripping schedule.

`mimirheim/core/model_builder.py` closes this gap directly: when two or more batteries are present, it creates one shared `bat_system_mode[t]` binary per step (before calling `add_variables`, so no device creates its own per-device copy alongside it) and hands it to every battery via `set_external_mode`. All batteries then share the same charge/discharge direction at each step, ruling out the roundtrip by construction rather than relying on the objective to make it unattractive. The same binary is created for EV chargers when two or more are configured, regardless of V2H capability — for a charge-only EV the discharge bound is trivially non-binding, so sharing the binary is harmless but keeps the activation logic uniform across all multi-device cases.

With only one battery (or one EV) present, this is unnecessary: there is no second device to roundtrip against, so the per-device `mode[t]` created by `add_variables` is used unchanged. The added cost is one binary variable per time step per device group — negligible at residential MILP scale.

## Idle-state binary (`active[t]`)

Battery and EV support an optional minimum operating power floor per direction (`min_charge_kw`, `min_discharge_kw`): hardware such as a DC-coupled inverter with a minimum PWM duty cycle cannot safely run below a threshold, so the floor expresses "run at or above this power, or do not run at all".

`mode[t]` (the charge/discharge direction binary) cannot express this alone when both floors are configured. `mode[t]` is binary and selects a direction, not an activity level: gating the charge floor on `mode[t]` and the discharge floor on `(1 - mode[t])` leaves no value of `mode[t]` under which the device can sit still — idling becomes infeasible and the device is forced to cycle on every step regardless of price.

`active[t]` supplies the missing third state: `active[t] = 0` holds the device at rest; `active[t] = 1` permits it to run in the direction `mode[t]` selects and arms whichever floor applies to that direction. With `active[t]` present, four states are reachable per step: idle, charge at or above `min_charge_kw`, discharge at or above `min_discharge_kw`, and an unfloored direction is still free down to zero. The constraint shape is:

```
charge_ac    ≤ max_charge_kw    × active[t]
discharge_ac ≤ max_discharge_kw × active[t]
charge_ac    ≥ min_charge_kw    × (mode[t] + active[t] - 1)
discharge_ac ≥ min_discharge_kw × (active[t] - mode[t])
```

The first two force both directions to zero when at rest (without them the solver could set `active[t] = 0` and still charge, escaping the floor entirely). The last two are Big-M floors: the right-hand side is only positive in the one mode/active combination each floor applies to, and zero or negative — hence slack — in every other combination.

**When `active[t]` is not created.** With at most one floor configured, the unfloored direction can always be driven to zero, so idling is already reachable through `mode[t]` alone and no extra binary is needed — this keeps the common case (no floors configured) variable-free.

**Why a shared `mode[t]` changes the requirement.** The reasoning above assumes a device owns its `mode[t]`. Once several devices share one direction binary (the anti-roundtrip binary above), a neighbour that wants to charge sets `mode[t] = 1` for everyone, and a device with only `min_charge_kw` set is then forced to charge whether or not it has headroom — one device at capacity would make the entire charging direction infeasible for the group, the opposite of what sharing is for. So when the mode is shared, either floor alone is enough to require `active[t]`, not just both together.

This applies identically to `Battery` (`mimirheim/devices/battery.py`) and `EvDevice` (`mimirheim/devices/ev.py`).

## Piecewise efficiency (battery and EV)

A single efficiency constant `η` cannot model the real behaviour of batteries and EV chargers, where efficiency varies with operating power. mimirheim uses piecewise linear segments to approximate the efficiency curve while keeping the model fully linear.

Each charge and discharge direction is split into segments, each with its own efficiency:

```python
class EfficiencySegment(BaseModel):
    power_max_kw: float = Field(gt=0)
    efficiency: float = Field(gt=0, le=1.0)
```

In config:

```yaml
batteries:
  battery_main:
    capacity_kwh: 10.0
    charge_segments:
      - { power_max_kw: 1.5, efficiency: 0.90 }
      - { power_max_kw: 1.0, efficiency: 0.95 }   # up to 2.5 kW total
    discharge_segments:
      - { power_max_kw: 2.5, efficiency: 0.95 }
```

For each direction the total power is the sum of the segment variables, each bounded by its segment's `power_max_kw`. The SOC update uses per-segment efficiency:

```
charge_seg[t, i]    ∈ [0, segment_i.power_max_kw]
total_charge[t]      = Σ_i charge_seg[t, i]
energy_stored[t]     = Σ_i segment_i.efficiency × charge_seg[t, i] × dt

discharge_seg[t, i] ∈ [0, segment_i.power_max_kw]
total_discharge[t]   = Σ_i discharge_seg[t, i]
energy_drawn[t]      = Σ_i (1 / segment_i.efficiency) × discharge_seg[t, i] × dt

soc[t] = soc[t−1] + energy_stored[t] − energy_drawn[t]
```

All constraints remain linear. The solver fills lower-efficiency segments first when the efficiency ordering is monotone — no binary variables are needed to enforce segment order for a concave efficiency curve. If the curve is not concave (e.g. efficiency dips in the middle), binary activation variables can be added per segment, but this is not expected for v1 batteries.

The same segment structure applies to EV charging. EV discharging (V2H) uses discharge segments if the hardware supports it; otherwise `discharge_segments` is empty.

**Segment count guidance:** 2–3 segments per direction is sufficient for most residential hardware. More segments increase binary count and solve time without meaningful accuracy gain.

**Single segment = power limit with flat efficiency.** A device with a hardware power cap but no known efficiency curve is expressed as one segment: `{ power_max_kw: 5.0, efficiency: 0.95 }`. The segment variable is bounded `∈ [0, 5.0]`, which is the power constraint. There is no separate `max_charge_kw` field — the sum of all segment `power_max_kw` values is the maximum power for that direction. This also covers infrastructure limits: if a grid connection caps EV charging at 7.4 kW, that is expressed as the segment bound, not a separate constraint elsewhere.

## Wear cost in objective terms

Battery and EV degradation is modelled as a per-kWh throughput cost added to the objective. This prevents the solver from cycling the battery aggressively to exploit small price spreads that do not justify the wear:

```
objective_terms(t)  =  +wear_cost_eur_per_kwh × (total_charge[t] + total_discharge[t]) × dt
```

`wear_cost_eur_per_kwh` is a config field on `BatteryConfig` and `EvConfig`. The term is added to the minimisation objective, so a positive value discourages cycling. Setting it to zero disables wear modelling. A typical value for a lithium battery is 0.02–0.05 €/kWh throughput. The correct value depends on the battery's cycle life warranty and replacement cost, so it is left to the user to configure.

## Vendor capability flags

`BatteryConfig` and `EvConfig` each carry a `capabilities` sub-object with flags that document hardware behaviour. These do **not** affect the solver model — they control how mimirheim post-processes and publishes the schedule.

```yaml
batteries:
  battery_main:
    capabilities:
      staged_power: false    # true = hardware only accepts discrete setpoints (e.g. 0/25/50/100%)
      zero_exchange: false   # true = inverter has a boolean closed-loop zero-exchange register
    outputs:
      exchange_mode: null    # MQTT topic; published when zero_exchange capability is true
```

- **`staged_power: true`** — the hardware cannot accept an arbitrary continuous power value. Before publishing the schedule setpoint, mimirheim rounds it to the nearest supported stage. The solver itself always produces continuous-valued schedules and is not affected by this flag.
- **`zero_exchange: true`** (battery, EV) / **`zero_export: true`** (PV) — the inverter or charger has a boolean closed-loop mode register. When set to `true`, the hardware uses its own current transformers to continuously prevent grid exchange (or export, for PV) until the flag is cleared. mimirheim publishes `"true"` or `"false"` to `outputs.exchange_mode` (or `outputs.zero_export_mode` for PV) once per solve cycle. The hardware performs all real-time enforcement autonomously.
- **EV `loadbalance: true`** — the EVSE supports autonomous excess-PV following. When `loadbalance_active=True` is asserted, the charger measures net grid current and clamps charge power to available PV surplus. mimirheim does not publish a numeric kW setpoint when this mode is active.

Only one device may hold the closed-loop enforcer role per time step. The arbitration engine in `mimirheim/core/control_arbitration.py` selects the enforcer and sets `DeviceSetpoint.zero_exchange_active` accordingly (see the Arbitration engine section below).

## ObjectiveBuilder

A single `ObjectiveBuilder` class translates the `strategy` field from `SolveBundle` into the MIP objective expression for the schedule.

```python
# mimirheim/core/objective.py
class ObjectiveBuilder:
    def add_hard_cap_constraints(self, ctx: ModelContext, grid: Grid, config: MimirheimConfig) -> None: ...
    def build(self, ctx, devices, grid, bundle, config) -> float: ...   # returns the solver budget left
```

`build()` returns the wall-clock budget remaining for the caller's solve, because a lexicographic strategy spends part of it internally.

One other component installs an objective and solves: `_probe_care_targets` in `model_builder.py`, which runs before `build()` on cycles where a battery full-charge target is due. It minimises the gap to each due battery's target — a feasibility question with no economics in it — purely to find a step the target can be pinned to, then hands the model back untouched apart from that constraint. `add_hard_cap_constraints` is public and idempotent so the probe can guarantee the grid caps are in place before it solves.

Internally it branches on `bundle.strategy`:

- **`minimize_cost`** — weighted objective dominated by `confidence[t] × (import_price[t] × import[t] − export_price[t] × export[t])`. Import and export penalties derived from `constraints` block are added.
- **`minimize_consumption`** — lexicographic two-solve: first minimise total grid import (Phase 1), then minimise full net cost subject to the import bound found in Phase 1 (Phase 2). Phase 2 uses the same objective as `minimize_cost`, so export revenue and device wear are still optimised within the import constraint. If Phase 1 finds no solution there is no bound to lock and no variable values to read, so the lock is skipped, Phase 2 solves for cost alone, and `SolveResult.strategy_degraded` is set. The same flag is set when Phase 1 returns a time-limited incumbent: the lock is applied, but to an achievable volume rather than a proven minimum. Either way the schedule is published under the requested strategy name, and the flag is what says the strategy's guarantee was not delivered. The flag is also set for any strategy by the floor-shortfall fallback of standby-loss thermal boilers (see "Soft tank floor"). Phase 1 and Phase 2 split the budget left after any preliminary solves.
- **`balanced`** — weighted combination of cost and self-sufficiency terms using `balanced_weights` from config.

All three modes add:
- Device wear terms from `device.objective_terms(t)` for each device
- Import/export hard cap enforcement from `constraints.import_limit_kw` / `constraints.export_limit_kw` (added as constraints, not objective terms)
- Confidence weighting: every economic term is multiplied by `bundle.horizon_confidence[t]`

`build_and_solve()` may therefore call the solver more than once: the `minimize_consumption` phase 1, and the full-charge probe on cycles where a target is due. Both are hidden behind the same signature — callers see one call and one `SolveResult` — and both take their time from `solver.time_limit_seconds` rather than adding to it.

## Power balance constraint

The power balance is the central constraint that couples all devices. It is assembled inside `build_and_solve()` after all devices have added their variables — not inside any device or in a separate class:

```python
for t in ctx.T:
    ctx.solver.add_constraint(
        sum(d.net_power(t) for d in devices) + grid.net_power(t) == 0
    )
```

This enforces that at every time step, total production equals total consumption. PV and discharging batteries contribute positive `net_power`; loads and charging devices contribute negative. The grid variable absorbs any imbalance within its configured limits. If no feasible balance exists (e.g. load exceeds all generation plus import limit), the solve returns `infeasible`.

## Thermal boiler and DHW tank dynamics

`ThermalBoilerDevice` and the DHW portion of `CombiHeatPumpDevice` model the tank as one well-mixed temperature `T_tank[t]` (°C at the end of step `t`), with `current_temp_c` from the MQTT sensor as the start value. Let `cap = V * c_p` be the thermal capacity in kWh/K, with `V` the volume in litres and `c_p = 0.001163` kWh/(litre·K). The heater is a binary `on[t]` delivering `P_heat = elec_power_kw * cop` kW of heat while on.

A thermal boiler uses one of two loss modes (exactly one is configured):

**Legacy cooling rate** (`cooling_rate_k_per_hour`). Standby loss and typical draws are lumped into a constant temperature drop:

```
T_tank[t] = T_tank[t-1] - cooling_rate_k_per_hour * dt + P_heat * dt / cap * on[t]
min_temp_c <= T_tank[t] <= setpoint_c          (hard, as explicit constraints)
```

**Standby loss** (`standby_loss_w` or `standby_loss_kw_per_k`, with `ambient_temp_c`). The loss is proportional to the tank's temperature above the room, and an optional draw forecast is subtracted per step (`draw_kw[t]`, kW thermal; 0 without a draw forecast). `standby_loss_w` is the datasheet standing loss measured at a 45 K difference and converts as `L = W / 45 / 1000` kW/K:

```
T_tank[t] = T_tank[t-1] + (P_heat * on[t] - L * (T_tank[t-1] - ambient_temp_c) - draw_kw[t]) * dt / cap
T_tank[t] >= min_temp_c - shortfall[t]          (soft floor, see "Soft tank floor")
T_tank[t] <= setpoint_c                         (hard)
```

The loss uses the start-of-step temperature, which keeps the equation linear (an explicit Euler step; at 15-minute steps and a typical tank the loss changes the temperature by well under 0.1 K per step, so the error is negligible).

**Minimum run-time via a start sentinel** (used whenever `min_run_steps > 1`). A binary `start[t]` detects the off-to-on transition and propagates the run length forward:

```
start[t] >= on[t] - on[t-1]                 (forces start[t]=1 on transition to on)
start[t] <= on[t]                            (start cannot be 1 while off)
on[t+τ]  >= start[t]   for τ in 1..min_run_steps-1, where t+τ < horizon
```

`start[t]` is constrained only from one side (`>=` on transition, `<=` while on), not pinned by equality, so the solver is free to leave it at 0 even while the device runs continuously — a spurious `start=1` would only tighten the run-length constraint further, which a cost-minimising objective never has a reason to do, so the solver naturally drives it to the correct value without an explicit equality. `start[t]` is not created for `t=0` (no prior step to compare against) or when `min_run_steps <= 1` (nothing to enforce).

**Additional refinements in `CombiHeatPumpDevice._add_min_run_constraints` and `SpaceHeatingDevice._add_min_run_constraints`** (both apply the sentinel mechanism to a single on/off indicator — `hp_on[t]` for the combi device):

- *Preventing fresh starts too close to the horizon end.* Without an extra guard, the solver could start a fresh run in the last step or two of the horizon: with no future steps left to constrain, the sentinel inequalities are trivially satisfied by a single-step run, defeating the minimum-run-length guarantee. For every step `t` where `t + min_run_steps > horizon` (a start here could not complete the required run inside the horizon), the constraint set adds `on[t] <= on[t-1]` (no fresh start allowed — the device may still continue a run already in progress) or, at `t=0` specifically, `on[0] == 0` (there is no prior step to continue from, so a run cannot even be in progress).

- *Propagating a `t=0` start explicitly.* `start[t]` is only defined for `t >= 1` (it compares against `t-1`), so the sentinel loop alone does not constrain what happens if the device is already on at `t=0` (e.g. still running from the previous solve cycle, short of the minimum run length). A direct constraint `on[tau] >= on[0]` for `tau` in `1 .. min_run_steps-1` propagates a `t=0` start forward, mirroring what the sentinel enforces for a start at any other step.

### Thermal boiler heat sources

A thermal boiler configured with `compressor` and/or `element` (instead of the legacy `elec_power_kw` and `cop`) is modelled as below. The compressor reuses the on/off binary `on[t]` and the start-sentinel minimum run; an element-only tank has no on/off binary and rejects `min_run_steps > 1`.

**Within-step convention.** Heat is added first and the cooling loss is removed afterwards. The highest temperature inside step `t` is therefore `T_tank[t-1] + rise` and the lowest is the lower endpoint, where `rise = heat_output_kw * dt / (V * c_p)`.

**Heating ceiling.** The compressor runs only when the step peak stays at or below `ceiling = min(compressor.max_temp_c, setpoint_c)`. The source limit is physical; the setpoint is the heating target. For `t >= 1`:

```
T_tank[t-1] + rise <= ceiling + M * (1 - on[t]),   M = max(0, upper + rise - ceiling)
```

`M` is the largest possible excess, so the constraint is inactive when the compressor is off. At `t = 0` the start temperature is a measured constant, and `on[0]` is fixed to 0 when `T0 + rise > ceiling`. Because the ceiling applies to the peak, not to the end-of-step temperature, a draw in the same step cannot hide heating above the limit. The cost is at most one step of unused headroom below the limit.

There is no end-of-step cap at the setpoint in this mode. A tank left hot by other heating (for example the appliance's own disinfection program) starts above every limit, cannot heat, and cools passively instead of making the model infeasible.

**Temperature bounds.** `T_tank[t] >= min_temp_c` as in legacy mode, and `T_tank[t] <= upper` with `upper = max(tank_heating_ceiling_c(), T0)`, where `tank_heating_ceiling_c()` is the largest effective source ceiling `min(max_temp_c, setpoint_c)`. A heated step ends at or below its source's ceiling (the peak is checked before the non-negative cooling), and an unheated step ends at or below its start, so the tank never exceeds that bound; it is implied by the dynamics and stated explicitly because the linearisation and the big-M values below need it. It must be the effective ceiling, not the largest source rating (`tank_max_temp_c()`, which validation keeps): with an element rated 65 C under a 55 C setpoint, a 65 C bound lets the LP relaxation run the compressor fractionally and store heat up to 65 C, priced as if the tank were cold, and the solver then cannot prove optimality within its time limit. The big-M values stay `upper + rise - ceiling` (compressor) and `upper - ceiling` (element); when `upper` equals a source's own ceiling (a start at or below it, and that source's ceiling the highest), they shrink to one step of the compressor's rise and to zero for the element.

**Electric power.** The compressor's electric power rises with the tank temperature, because a hotter tank means a higher condensing temperature. It is a straight line in the start-of-step temperature, shifted by the source temperature:

```
P[t] = (intercept + s_src * (T_src - T_ref)) * on[t] + slope * z[t],   z[t] = on[t] * T_tank[t-1]
```

`T_src` is the optional runtime source temperature; when it is missing or unusable the reference `T_ref` is used. At `t = 0`, `T_tank[t-1]` is the measured constant (clamped to the validated range `[min_temp_c - 5, tank_max_temp_c()]`), so `P[0]` is linear without help.

For `t >= 1` the product of a binary and a bounded continuous variable is replaced by `z[t]` with four inequalities (an exact linearisation, sometimes called McCormick envelopes; it is exact rather than approximate because one factor is binary):

```
z[t] >= lower * on[t]
z[t] <= upper * on[t]
z[t] >= T_tank[t-1] - upper * (1 - on[t])
z[t] <= T_tank[t-1] - lower * (1 - on[t])
```

With `on[t] = 0` the first two force `z[t] = 0` and the last two are slack; with `on[t] = 1` the last two force `z[t] = T_tank[t-1]` and the first two are slack. `lower = min_temp_c` and `upper` as above are valid bounds on `T_tank[t-1]`, so no feasible schedule is cut off. When `slope = 0` the power does not depend on the tank temperature and `z` is not created.

The compressor runs full steps only (no partial duty within a step), so the product is exact and the minimum run acts on real operation. The config validator checks that the power is finite and positive at the four corners of (tank range x source range); the power is linear in both, so every value in between is positive too.

**Minimum run across solves.** `start[t]` exists only for `t >= 1`, so on its own the minimum run does not constrain step 0: a compressor could run a single step at t=0 in every solve and never honour `min_run_steps`. The optional input `current_run_minutes` (0 = off) closes that gap:

- `0`: running at t=0 is a start, so `on[tau] >= on[0]` for `tau` in `1 .. min_run_steps-1`.
- Above 0 and short of `min_run_steps * step_minutes`: the run started before this solve. The leading `ceil(remaining_minutes / step_minutes)` steps are forced on, but only while the step peak `T0 + t * (rise - cool) + rise` stays at or below the ceiling. While forced on (with the element excluded) the trajectory is fixed, so this is a constant check, not a constraint. The appliance stops at its limit whatever its minimum run, and forcing past that point would make the model infeasible.
- At or past the minimum: no constraint, so the compressor may stop at t=0, and staying on is a continuation rather than a new start.
- Unknown (`None`): no constraint, as before this input existed.

Runs that would extend past the horizon end are truncated there; the next solve sees the run in `current_run_minutes` and continues it.

**Terminal value.** The end-of-horizon reward converts the heat stored above `min_temp_c` into the electricity needed to replace it. With a compressor the conversion uses `cop_ref = heat_output_kw / elec_kw(setpoint_c, source_ref_temp_c)`, the compressor's COP at the setpoint; an element-only tank uses 1.0, and a legacy tank its `cop`.

**Element.** The element converts electricity to heat one to one. Its power `elem_kw[t]` is continuous in `[0, power_kw]`, so it can stop exactly at a target temperature (the executor ends heating when the target is reached). A binary `elem_on[t]` exists only to keep the element out of compressor steps and to switch its ceiling:

```
elem_kw[t] <= power_kw * elem_on[t]
on[t] + elem_on[t] <= 1                                   (with a compressor)
T_tank[t-1] + elem_kw[t] * dt / (V * c_p) <= ceiling_e + M_e * (1 - elem_on[t]),   M_e = max(0, upper - ceiling_e)
```

with `ceiling_e = min(element.max_temp_c, setpoint_c)`. When `elem_on[t] = 0` the power is 0, and `M_e` is the largest possible excess of the previous temperature over the ceiling, so a tank above the element limit cools passively. The element's electric power has no temperature product, so continuous operation is exact. The tank dynamics add both sources: `T_tank[t] = T_tank[t-1] - cool + rise * on[t] + elem_kw[t] * dt / (V * c_p)`, and the electric draw is the compressor power plus `elem_kw[t]`. The wear cost applies to the compressor power only; an element has no compressor to wear out.

### Soft tank floor

In standby mode the floor `min_temp_c` is soft, because a forecast hot water draw can exceed what the heater can supply in time (a long shower), and a hard floor would then make the whole solve infeasible, leaving every device without a plan. In practice the appliance also starts heating by itself during such a draw, so a brief dip below the floor is physical.

`shortfall[t] >= 0` (K) measures the dip, and `T_tank[t]` has no fixed lower bound in this mode (a large draw can take the tank more than a few kelvin below the floor). `floor_shortfall_kh` returns `sum(shortfall[t] * dt)` in K·h. Legacy tanks have no shortfall variables at all.

**Lexicographic priority.** Holding the floor comes before every other goal, and a weighted penalty cannot guarantee that (it is a compromise whose outcome depends on prices, units and the import lock of `minimize_consumption`). Instead `_bound_floor_shortfall` in `build_and_solve`, after the hard caps and before the battery-care probe:

1. Returns at once when no tank has shortfall variables, so other configurations keep an identical solve sequence.
2. Minimises the total shortfall alone, with a sixth of the cycle budget.
3. With a solution (optimal or a time-limited incumbent), reads `S*` and adds the hard constraint `sum(shortfall[t] * dt) <= S* + 1e-3`. When the floor can be held, `S* = 0` and the tank behaves exactly like a hard floor. An incumbent bound is valid but may be looser than the true minimum.
4. When the model is proven infeasible, adds nothing; the main solve reports it through the fault path.
5. Without a solution in its time, keeps the shortfall objective: the probe and the strategy are skipped, the rest of the budget minimises shortfall, and the result is marked `strategy_degraded`. The floor is never silently dropped or forced hard on a timeout.

Everything after the bound (the probe, every strategy and the terminal value) runs unchanged and cannot trade tank temperature away, and no shortfall term enters their objectives, so the solver's relative gap applies to the secondary objective alone. The time spent on the pre-solve and the probe is deducted once: `ObjectiveBuilder.build(..., time_budget_s=remaining)` receives what is left, which `minimize_consumption` splits between its phases. `apply_gain_threshold` leaves a degraded result unchanged, because zeroing part of its dispatch could break the constraints it was solved under.

### Heat sources with standby loss

The heat mode (legacy heater, or `compressor` and/or `element`) and the loss mode (`cooling_rate_k_per_hour`, or standby loss with `ambient_temp_c` and optionally a draw forecast) are independent choices. Every combination uses one tank equation per step:

```
T_tank[t] = T_tank[t-1] + heat_k[t] - loss_k[t]
heat_k[t] = elec_power_kw * cop * on[t] * dt / (V * c_p)                        (legacy heater)
          = (heat_output_kw * on[t] + elem_kw[t]) * dt / (V * c_p)              (heat sources)
loss_k[t] = cooling_rate_k_per_hour * dt                                         (cooling rate)
          = (L * (T_tank[t-1] - T_room) + draw_kw[t]) * dt / (V * c_p)            (standby loss)
```

The within-step convention is unchanged (heat added first, loss removed afterwards), so the heating ceilings of the sources still bound `T_tank[t-1] + heat` and draws cannot hide overheating. The floor is hard with the cooling rate and soft (`T_tank[t] >= min_temp_c - shortfall[t]`, with the lexicographic shortfall bound above) with standby loss, in both heat modes; the shortfall bound sees every tank that has shortfall variables.

**Bounds.** Only the compressor's exact product `z[t] = on[t] * T_tank[t-1]` needs finite bounds on the tank temperature. A legacy heater or an element-only tank with standby loss has no lower bound, as before. A tank with a compressor keeps `T_tank[t] >= min_temp_c - 5` in both loss modes, the range over which the validator proves the compressor power positive. With standby loss, a compressor tank measured colder than that at the start (a cold start) is modelled as starting at `min_temp_c - 5`: extending the bound down to the measurement would use the compressor's power line below its validated range, where a steep curve turns negative and a running compressor would count as generation. The plan is then slightly optimistic about the stored heat, only in this rare case, and the planner heats such a tank immediately anyway; the next solve starts from the new measurement. With standby loss the floor is soft between `min_temp_c - 5` and `min_temp_c`; a forecast draw that would take such a tank more than 5 K below the floor despite full heating makes the solve infeasible, and production keeps its last schedule. This is a deliberate exception to the soft floor's "never infeasible" behaviour, for this one combination. The upper bound of a compressor tank is `max(tank_heating_ceiling_c(), T0)` (the effective ceiling, see "Thermal boiler heat sources"): a hot water tank stands in a colder room (the validator requires `ambient_temp_c <= min_temp_c - 5` with a compressor, and the model start is never below that), so it only loses heat to the room. An element-only tank with standby loss has no such validator, so the room may be warmer than the tank; with `a = L * dt / (V * c_p) <= 1`, a step without heating ends at or below `max(U, T_room)`, and a heated step, allowed only while `T[t-1] + h <= ceiling` with `h` one step of full element heat, ends at or below `max(ceiling, T_room) + a * h`. Its upper bound is therefore `max(tank_heating_ceiling_c(), T0, T_room) + a * h`.

**Validation.** Standby loss must satisfy `L * 0.25 h <= V * c_p` (`a <= 1` at the 15-minute step), so the exact step never overshoots the room. A tank with a compressor and standby loss needs `ambient_temp_c <= min_temp_c - 5`.

**Minimum run across solves.** The carry-over of a compressor run that started before the solve predicts the forced steps with the same equation: `T <- T + rise - loss_k`, with the standby loss and the draw forecast when configured, and forces only the steps whose peak `T + rise` stays at or below the ceiling.

## Space heating heat pump model

`SpaceHeatingDevice` supports two modes configured via `SpaceHeatingConfig.mode`:

- **On/off** — `hp_on[t] ∈ {0, 1}`. Heat output at step $t$ is `hp_on[t] * elec_power_kw * cop`. An optional `min_run_steps` constraint prevents frequent cycling.
- **SOS2 (modulating)** — An SOS2 set allows the heat pump to operate at any power level between `min_power_fraction * elec_power_kw` and `elec_power_kw`, or be completely off. SOS2 encodes a piecewise linear function without additional binaries; only two adjacent breakpoint weights are non-zero at any feasible solution.

**Degree-days path (no BTM):** When `building_thermal` is not configured, a single constraint requires the total heat delivered over the horizon to meet the demand `heat_needed_kwh`:

```
Σ_t hp_heat[t] * dt >= heat_needed_kwh
```

The device is excluded entirely (no variables added) when `heat_needed_kwh == 0.0` and no BTM is configured.

**BTM path:** See the Building thermal model section below.

## Combi heat pump model

`CombiHeatPumpDevice` operates in one of three states per time step: DHW mode, SH mode, or idle. A mutual exclusion constraint ensures at most one mode is active:

```
dhw_mode[t] + sh_mode[t] <= 1,    dhw_mode[t], sh_mode[t] ∈ {0, 1}
```

The DHW mode feeds the hot-water tank (same dynamics as `ThermalBoilerDevice`). The SH mode delivers space heating power `sh_mode[t] * elec_power_kw * cop_sh` kW of thermal output.

When `building_thermal` is not configured, the SH mode power must satisfy the aggregate demand `heat_needed_kwh` over the horizon (same as the space heating HP degree-days constraint). When `building_thermal` is configured, the BTM replaces the degree-days constraint for the SH portion.

## Building thermal model (BTM)

The BTM is an optional feature on `SpaceHeatingDevice` and `CombiHeatPumpDevice`. It replaces the degree-days demand constraint with explicit indoor temperature tracking. The primary motivation is enabling pre-heating: storing heat in the building fabric during cheap-electricity periods and reducing HP operation during expensive periods, without violating indoor comfort.

**Physical model.** The building is treated as a single lumped thermal mass $C$ (kWh/K) exchanging heat with the outdoor environment via a heat loss coefficient $L$ (kW/K). The first-order discrete ODE is:

$$T_{in}[t] = T_{in}[t-1] + \frac{\Delta t}{C} \left( P_{heat}[t] - L \cdot (T_{in}[t-1] - T_{out}[t]) \right)$$

Rearranging for the solver (all decision variables on the left):

$$T_{in}[t] - \alpha \cdot T_{in}[t-1] - \frac{\Delta t}{C} \cdot P_{heat}[t] = \beta_{out} \cdot T_{out}[t]$$

where $\alpha = 1 - \Delta t \cdot L / C$ and $\beta_{out} = \Delta t \cdot L / C$.

For $t = 0$, $T_{in}[t-1]$ is the measured `current_indoor_temp_c` (a constant, not a variable):

$$T_{in}[0] - \frac{\Delta t}{C} \cdot P_{heat}[0] = \alpha \cdot T_{in,0} + \beta_{out} \cdot T_{out}[0]$$

**Comfort bounds.** The variable `T_indoor[t]` is bounded at declaration:

```
T_indoor[t] ∈ [comfort_min_c, comfort_max_c]
```

These are hard bounds in the solver, not soft constraints. If the comfort band cannot physically be maintained (e.g. the outdoor forecast is extremely cold and `elec_power_kw` is insufficient), the solve returns infeasible. The operator must either widen the comfort band or increase HP capacity.

**Linearity.** The BTM introduces no bilinear or non-linear terms. `P_heat[t]` is itself a linear expression in existing HP variables (binary × affine, or SOS2), and the ODE coefficients $\alpha$, $\beta_{out}$, $\Delta t / C$ are all scalar constants computed before the model is built. The BTM adds exactly $H$ continuous variables and $H$ equality constraints.

**Outdoor forecast format.** The `outdoor_temp_forecast_c` list is already at 15-minute resolution — one value per solver step. No resampling is applied. If the list is shorter than the active horizon, `add_constraints()` raises `ValueError` with the device name, which the solve loop catches and logs before skipping the solve.

## Full-charge target probe (two-phase witness solve)

`_probe_care_targets` in `mimirheim/core/model_builder.py` decides, on the cycles where a battery's periodic full-charge policy (`soc_ratchet`, see README.md's "Periodic full charge" section for the user-facing behaviour) is due, which step and SOC value to pin as a hard constraint. This section covers the two algorithmic choices behind that function that are not part of the user-facing behaviour: why it asks the solver rather than computing reachability directly, and why it minimises a *sum of per-battery gaps* rather than total stored energy.

**Why ask the solver.** Whether a battery can reach a given SOC by a given step depends on charge derating, the minimum charge power, a piecewise (and possibly non-monotonic) efficiency curve, the load, the import limit, and every other device sharing the connection, all at once. This cannot be estimated accurately outside the solver — an earlier version of this feature tried to do so directly and was repeatedly wrong in both directions across several review rounds. Instead, the function solves the model once with an objective that has no economics in it: minimise the total SOC gap between each due battery and its own target across the horizon. The added gap variables do not restrict the feasible set, so this probe is feasible whenever the model itself is. The resulting trajectory is a **witness**: every target imposed afterwards is one the witness already satisfies, which is what guarantees the policy can never make the real solve infeasible.

**Why sum of per-battery gaps, not total stored energy.** An objective of maximising `Σ soc` across all batteries would reward topping up an already-efficient battery past its own target before charging a less efficient one at all — a jointly optimal trajectory could then leave one battery short even when a trajectory satisfying both exists. Summing each battery's own shortfall avoids this: a kWh only counts toward the objective while that specific battery is below its own target, so there is no incentive to over-fill one at another's expense.

**Known under-enforcement cases.** The gap-sum objective can still prefer a trajectory that never reaches a target that is in fact reachable, in two situations: a battery that hovers just below the threshold for many steps can score better than one that touches it once and is then forced back down; and with two batteries, refilling an already-satisfied one can shave more off the total gap than lifting the other to its own threshold. In both cases the function reduces the enforced target to what the witness actually achieved, which is a strictly correct floor (never infeasible), but understates what was achievable. This is a bounded, self-correcting loss — the next cycle's probe retries with fresh state — rather than a proven optimum. The alternative that avoids it (a binary per battery per step asking "can it reach the target at *some* step") is a disjunction, not a sum, and would add one binary variable per battery per step to answer a question that only matters on the rare cycles a charge is due.

The gap variables exist only for this probe solve and are never added to the economic objective, so they cannot be outbid by a priced preference from any strategy. `_CARE_EPS_KWH` is a small tolerance applied when comparing the witness SOC to the target: CBC returns values a few ULPs off the true optimum, so without it a target sitting exactly on the SOC variable's upper bound could fall into the "unreached" branch on every cycle.

## SOC ratchet floor clamp

The `soc_ratchet` policy's dynamic minimum SOC (see README.md's "Periodic full charge (`soc_ratchet`)" section for the user-facing behaviour) is applied in `Battery._add_care_constraints` as `soc[t] >= min(plan.floor_kwh, inputs.soc_kwh)` for every step, rather than `soc[t] >= plan.floor_kwh` directly.

The `min` matters: a floor that has just stepped up will often sit above the current SOC, because the step is precisely what happens when the battery has been sitting low. An unconditional `soc[t] >= floor` would then be infeasible at `t=0` (SOC cannot jump), losing the whole schedule to protect a policy about cell balancing. Clamping to the current SOC instead reproduces the hardware behaviour: an inverter with a floor above the current SOC does not teleport the battery, it simply stops discharging further.

**Known limitation.** The clamp is one constant for the whole horizon, so a battery starting below the floor may charge above it and then discharge back down to where it started — real hardware would hold the floor once reached. Expressing "once above, stay above" needs either a binary per step (solve-time cost on every battery, every cycle) or a forced charge ramp (buys energy without consulting prices). Neither is used; the full-charge target (see "Full-charge target probe" above) is what actually forces the charge, so the gap this leaves is bounded — the battery cannot end up worse off than it started, and the balance charge still happens on schedule.

## Power derating near SOC extremes

`Battery` supports two optional linear derating regions, configured via `reduce_charge_above_soc_kwh`/`reduce_charge_min_kw` and `reduce_discharge_below_soc_kwh`/`reduce_discharge_min_kw`. They model real inverter behaviour: charge power is reduced as the battery approaches full capacity, and discharge power is reduced as it approaches minimum SOC, both approximately linearly in SOC.

Each region is a two-point linear function rearranged into LP form. For charge derating, the two points are `(soc = reduce_charge_above_soc_kwh, power = max_charge_kw)` and `(soc = capacity_kwh, power = reduce_charge_min_kw)`, giving slope `slope_c = (reduce_charge_min_kw - max_charge_kw) / (capacity_kwh - reduce_charge_above_soc_kwh)` (always negative, since min < max and the denominator is positive). Rearranged:

```
charge_total[t] - slope_c * soc_prev <= max_charge_kw - slope_c * reduce_charge_above_soc_kwh
```

Discharge derating is the mirror image, with slope `slope_d = (reduce_discharge_min_kw - max_discharge_kw) / (reduce_discharge_below_soc_kwh - min_soc_kwh)`.

Both constraints are safe to add unconditionally: outside the derated region the right-hand side exceeds the segment-bound maximum power, so the constraint is slack and has no effect. Both are evaluated against the **start-of-step** SOC (`soc_prev`, i.e. `soc[t-1]` or the initial reading at `t=0`), because that is what a real inverter observes when deciding how much power to allow for the step. Using the end-of-step SOC (`soc[t]`) would create a circular dependency between the power decision and the resulting SOC — still linear and solvable, but not physically what the inverter does.

## EV charge derating

`EvConfig` accepts the same `reduce_charge_above_soc_kwh`/`reduce_charge_min_kw` pair as `BatteryConfig`. The ceiling line is built by `charge_derate_line` in `mimirheim/devices/ev.py` from the two points `(reduce_charge_above_soc_kwh, sum of charge_segments power_max_kw)` and `(capacity_kwh, reduce_charge_min_kw)`. The constraint has the same form as the battery's (see "Power derating near SOC extremes") and is evaluated against start-of-step SOC. The deliverability clamp for the departure target uses the same line through `max_charge_energy_kwh`, stepping the SOC with the solver's per-step bound and filling segments highest-efficiency first, so a clamped target is exactly reachable.

**Delivered power versus setpoint.** `charge_seg[t, i]` is the delivered power: what the vehicle draws. It is bounded by the ceiling line and drives the SOC balance, the power balance and the wear cost. The setpoint published to the EVSE is computed after the solve in the publisher as `max(delivered, min_charge_kw)` when `delivered` exceeds a small tolerance, and 0 otherwise. No solver variable represents it, because it drives nothing physical. Without derating the two coincide.

**Known limitation: start-of-step optimism.** The ceiling is evaluated at start-of-step SOC and steps are 15 minutes, so the model lets the vehicle charge at the higher power for a whole step even as its SOC climbs into the taper. A steep taper is therefore modelled somewhat optimistically (roughly a third too short for the Nissan Leaf sessions that motivated the feature). Parameters should be fitted with that in mind. End-of-step SOC would create a circular dependency between power and SOC and is not used.

**Calibration.** The taper ends at `capacity_kwh`, so `capacity_kwh` should be the SOC at which charging actually stops, not the nominal pack size.

### EV charge derating floor relaxation

When `min_charge_kw` is set, the solver requires `delivered >= min_charge_kw` while charging. In the derated zone the ceiling falls below `min_charge_kw`, and a vehicle can keep charging below it while the EVSE stays at its minimum current. The unrelaxed floor would make the model infeasible there, so it is relaxed in that zone only.

The relaxation is added only when derating and `min_charge_kw` are both set and `min_charge_kw > reduce_charge_min_kw`; otherwise the ceiling never falls below the floor. `derate_floor_relaxed[t]` is a binary that is 1 when the start-of-step SOC is at or above `soc_break`, the SOC at which the ceiling line crosses `min_charge_kw`: `soc_break = (min_charge_kw - rhs_c) / slope_c`. Two Big-M constraints link it to the SOC:

```
soc_prev - soc_break <= big_m * relaxed[t]
soc_break - soc_prev <= big_m * (1 - relaxed[t])
```

`big_m = capacity_kwh - min_soc_kwh` is the largest possible gap, so the inactive side is always slack. `relaxed[t]` is subtracted from the floor's indicator term (`min_charge_kw * (active[t] - relaxed[t])`, and the analogous V2H form), which removes the floor in the derated zone and leaves it unchanged in the normal zone. Dropping the floor everywhere instead would allow unphysical sub-floor delivered power in the normal zone, which is why the relaxation is region-specific.

## EV availability gate

`EvDevice.add_constraints` (`mimirheim/devices/ev.py`) forces all charge (and V2H discharge, if configured) variables to zero for every step when `inputs.available` is `False`, and adds no SOC tracking constraint at all for that solve.

Forcing the power variables to zero is the most operationally important constraint on this device: without it, the solver could schedule charge power for a vehicle that is not physically connected. That setpoint would reach the charger hardware and either be ignored (if the charger itself detects no vehicle) or, on hardware that trusts the setpoint, fault.

SOC tracking constraints are omitted entirely, rather than pinned to a fixed value, because the SOC is not a meaningful quantity while the vehicle is away — there is no cell chemistry connected to the model to track. Adding an SOC equality constraint with no valid energy balance behind it (no charger delivering power to source it) would make the model infeasible instead of merely inert.

## Hybrid inverter DC bus power balance

`HybridInverterDevice` (`mimirheim/devices/hybrid_inverter.py`) models a single unit that integrates a PV MPPT input, a battery on the DC bus, and an AC grid connection — the key structural difference from an AC-coupled battery plus a separate PV device. PV can charge the battery directly across the DC bus without any AC round-trip, and both directions of AC/DC conversion share the inverter's own efficiency.

This is expressed as an explicit DC bus balance constraint, in addition to the battery's own charge/discharge Big-M guard (see "Split charge/discharge variables" above, which applies unchanged to `bat_charge_dc[t]`/`bat_discharge_dc[t]`/`mode[t]`):

```
pv_dc[t] + bat_discharge_dc[t] + ac_to_dc[t] * eff_inv
  - bat_charge_dc[t] - dc_to_ac[t] / eff_inv == 0
```

All DC-bus power sources (PV, battery discharge, AC imported and converted to DC) must equal all DC-bus sinks (battery charge, DC consumed to produce the AC export) at every step.

**Inverter direction binary (`inv_mode[t]`).** A single-stage inverter cannot convert AC→DC and DC→AC at the same time. Without a guard, the LP relaxation could do both simultaneously (e.g. to exploit a spread between `ac_to_dc` and `dc_to_ac` bounds), which no physical inverter can do. `inv_mode[t]` gates each direction with the same Big-M pattern as the battery's own `mode[t]`:

```
ac_to_dc[t] ≤ (max_charge_kw / eff_inv)                    × inv_mode[t]
dc_to_ac[t] ≤ (max_discharge_kw + max_pv_kw) × eff_inv × (1 − inv_mode[t])
```

This is a second, independent direction binary from the battery's `mode[t]`: the battery can be charging (`mode[t]=1`) while the inverter is in AC→DC mode supplying that charge from PV and the grid together, or while the inverter is idle on the AC side because PV alone covers the charge — the two binaries are not required to move together.
