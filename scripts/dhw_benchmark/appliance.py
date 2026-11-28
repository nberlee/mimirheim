"""The 1-minute appliance model shared by every arm (ticket 04, step 4b).

Each quarter the executor hands the appliance one schedule step (a band and
a source) and the quarter's recorded minutes. Per minute, in this order of
precedence (plan R1, R2, S1; spec §4, §5, §12.4):

1. Recorded legionella: the recorded electricity is replayed and the
   recorded heat input acts on the simulated state; no simulated compressor
   or element heat. A minute whose heat input is invalid adds no heat
   (counted).
2. Recorded space heating: the recorded electricity is replayed and the
   compressor is busy, so no simulated hot water run starts and a running
   one is interrupted (counted; a violation when a configured minimum run
   is cut). An element step still heats A_high, its electricity added.
3. Otherwise the calibrated auxiliary power, plus:
   - an element step (electric-only): the element heats A_high at its
     power while A_high is below the high target; the compressor is off,
     except that a running compressor first completes a configured minimum
     run (spec §5: the appliance enforces cycling obligations);
   - a compressor step: the thermostat starts when the mean of the top and
     lower probe nodes falls below the low target and the minimum off time
     has passed, and stops when the stop rule (the same probe mean, spec
     §24) reaches the high target (not before a configured minimum run). A running minute draws compressor power
     from the power model and delivers coil heat through
     ``calib_heat.solve_coils`` with the COP cap and domain clamping.

A missing recorded minute counts as idle (spec §14.3: no recorded space
heating). Draws come per minute from the caller; requested, delivered and
unmet heat are summed, and a minute with unmet heat counts as below comfort
(the outlet B_high under 40 C, spec §13.2).

This module simulates the appliance and the tank; it does not decide
commands, settle costs or run the battery.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field, replace
from typing import Literal

from dhw_benchmark.calib_heat import (
    A_HIGH,
    A_LOW,
    B_LOW,
    CoilSystem,
    HeatInput,
    heat_input_detail,
    solve_coils,
)
from dhw_benchmark.calib_runs import StopRule, probe_mean, stop_quantity
from dhw_benchmark.compressor import PowerModel
from dhw_benchmark.inputs import TankRow
from dhw_benchmark.model import CalibratedModel
from dhw_benchmark.plant import COMFORT_TEMP_C, PlantState, step_minute

Source = Literal["compressor", "element"]
_H = 1.0 / 60.0  # hours per minute
_ROUNDING_KWH = 1e-12  # unmet heat below this is floating-point noise of the draw split


@dataclass(frozen=True)
class StepCommand:
    """One schedule step as the appliance executes it.

    Attributes:
        band_low_c: Low target (start below it).
        band_high_c: High target (stop at it).
        source: ``compressor`` (thermostat) or ``element`` (electric-only).
        fallback: The step is the fallback band, not a planned step.
        enabled: Hot water heating is allowed; when False neither source
            starts and a running compressor stops unless a configured
            minimum run is owed (ticket 05, T4).
    """

    band_low_c: float
    band_high_c: float
    source: Source
    fallback: bool
    enabled: bool = True


@dataclass(frozen=True)
class ApplianceState:
    """The appliance between minutes.

    Attributes:
        plant: Node temperatures.
        running: The compressor runs a hot water run.
        run_minutes: Minutes in the current run.
        off_minutes: Minutes since the compressor last ran (hot water,
            space heating or legionella).
        element_on: The element heated in the previous minute.
    """

    plant: PlantState
    running: bool
    run_minutes: int
    off_minutes: int
    element_on: bool = False


@dataclass(frozen=True)
class MinuteInput:
    """One minute's recorded data.

    Attributes:
        row: The recorded minute, or None when missing.
        source_c: Source temperature for the minute (fallback chain applied
            by the caller).
        draw_kwh: Draw heat requested in the minute (kWh at 40 C).
        replay_kw: Electricity to replay in a recorded space heating or
            legionella minute, resolved by the caller (the recorded value,
            or the fill of plan R7); None when unknown (counted, 0 used).
    """

    row: TankRow | None
    source_c: float
    draw_kwh: float
    replay_kw: float | None = None


@dataclass
class QuarterTotals:
    """What happened in one quarter.

    Attributes:
        hp_kwh: All heat-pump electricity (replay, aux, compressor, element).
        replay_kwh: Replayed electricity (space heating, legionella).
        aux_kwh: Calibrated auxiliary electricity.
        compressor_kwh: Simulated compressor electricity for hot water.
        element_kwh: Simulated element electricity.
        heat_kwh: Simulated heat into the tank (coil and element; legionella
            replay excluded).
        requested_kwh: Draw heat requested.
        delivered_kwh: Draw heat delivered.
        unmet_kwh: Draw heat not delivered.
        unmet_minutes: Minutes with unmet draw heat.
        starts: Thermostat starts.
        backstop_starts: Starts while the step was the fallback band.
        run_minutes: Minutes the compressor ran for hot water.
        interruptions: Runs interrupted by recorded space heating or legionella.
        arbitration_violations: Interruptions that cut a configured minimum run.
        cop_cap_minutes: Minutes at the COP cap (amendment AL).
        domain_clamp_minutes: Minutes clamped to the calibrated domain (AG).
        power_clamp_minutes: Minutes with the power model clamped.
        legionella_no_heat_minutes: Legionella minutes with invalid heat input.
        replay_missing_minutes: Replayed minutes without a resolved power.
        start_minutes: Minute index in the quarter of each compressor start.
        element_start_minutes: Minute index of each element start.
    """

    hp_kwh: float = 0.0
    replay_kwh: float = 0.0
    aux_kwh: float = 0.0
    compressor_kwh: float = 0.0
    element_kwh: float = 0.0
    heat_kwh: float = 0.0
    requested_kwh: float = 0.0
    delivered_kwh: float = 0.0
    unmet_kwh: float = 0.0
    unmet_minutes: int = 0
    starts: int = 0
    backstop_starts: int = 0
    run_minutes: int = 0
    interruptions: int = 0
    arbitration_violations: int = 0
    cop_cap_minutes: int = 0
    domain_clamp_minutes: int = 0
    power_clamp_minutes: int = 0
    legionella_no_heat_minutes: int = 0
    replay_missing_minutes: int = 0
    start_minutes: list[int] = field(default_factory=list)
    element_start_minutes: list[int] = field(default_factory=list)


class Appliance:
    """The appliance thermostat, sources and tank, minute by minute.

    Args:
        model: The scenario's calibrated model.
        power: The compressor power model.
        element_kw: Element electric power (COP 1).
        min_off_minutes: Minimum time between compressor runs.
        min_run_minutes: Minimum hot water run, or None when unknown (spec
            §21: not enforced).
        stop_rule: The calibrated stop rule.
        comfort_c: Comfort temperature at the outlet; must equal the plant's
            40 C (spec §13.2), which the draw accounting uses.

    Raises:
        ValueError: If ``comfort_c`` differs from the plant's comfort
            temperature.
    """

    def __init__(
        self,
        model: CalibratedModel,
        power: PowerModel,
        element_kw: float,
        min_off_minutes: int,
        min_run_minutes: int | None,
        stop_rule: StopRule,
        comfort_c: float,
    ) -> None:
        self._model = model
        self._plant = model.params.plant(model.settings)
        self._cop = model.params.cop()
        self._law = model.params.law(model.settings)
        self._power = power
        self._element_kw = element_kw
        self._min_off = min_off_minutes
        self._min_run = min_run_minutes
        self._stop_rule = stop_rule
        if comfort_c != COMFORT_TEMP_C:
            raise ValueError(f"comfort_c must be {COMFORT_TEMP_C} C (spec §13.2), got {comfort_c}")
        self._first, self._second = (A_LOW, B_LOW) if model.settings.coil_order == "A" else (B_LOW, A_LOW)
        self._index = 0  # minute index within the current quarter, for start events

    def run_quarter(
        self, state: ApplianceState, command: StepCommand, minutes: Sequence[MinuteInput]
    ) -> tuple[ApplianceState, QuarterTotals]:
        """Run the minutes of one quarter under one schedule step.

        Args:
            state: The appliance at the quarter's start.
            command: The step to execute.
            minutes: The quarter's minutes in order.

        Returns:
            The appliance at the quarter's end and the quarter's totals.
        """
        totals = QuarterTotals()
        for index, minute in enumerate(minutes):
            self._index = index
            state = self._minute(state, command, minute, totals)
        return state, totals

    def _interrupt(self, state: ApplianceState, totals: QuarterTotals) -> ApplianceState:
        """A recorded mode takes the compressor from a running hot water run."""
        if state.running:
            totals.interruptions += 1
            if self._min_run is not None and state.run_minutes < self._min_run:
                totals.arbitration_violations += 1
        return replace(state, running=False, run_minutes=0, off_minutes=0)

    def _element_heat(self, state: ApplianceState, command: StepCommand, totals: QuarterTotals) -> float:
        """Element power this minute (enabled electric-only step, A_high below the high target)."""
        if not command.enabled or command.source != "element" or state.plant.temps_c[A_HIGH] >= command.band_high_c:
            return 0.0
        if not state.element_on:
            totals.element_start_minutes.append(self._index)
        totals.element_kwh += self._element_kw * _H
        totals.heat_kwh += self._element_kw * _H
        return self._element_kw

    def _replay(self, minute: MinuteInput, totals: QuarterTotals) -> float:
        """The resolved replay power of a recorded space heating or legionella minute."""
        if minute.replay_kw is None:
            totals.replay_missing_minutes += 1
            return 0.0
        return minute.replay_kw

    def _minute(
        self, state: ApplianceState, command: StepCommand, minute: MinuteInput, totals: QuarterTotals
    ) -> ApplianceState:
        row = minute.row
        mode = row.mode if row is not None else None
        temps = state.plant.temps_c
        heat = HeatInput(direct_kw=[0.0] * 4)
        element = 0.0

        if row is not None and mode == "legionella":
            state = self._interrupt(state, totals)
            replay = self._replay(minute, totals)
            totals.replay_kwh += replay * _H
            totals.hp_kwh += replay * _H
            detail = heat_input_detail(
                row, self._model.settings.aux_kw, temps, self._cop, self._law, self._model.domain
            )
            if isinstance(detail, tuple):
                heat, solved = detail
                if solved is not None:
                    totals.cop_cap_minutes += solved.capped
                    totals.domain_clamp_minutes += solved.clamped
            else:
                totals.legionella_no_heat_minutes += 1
        elif row is not None and mode == "space_heating":
            state = self._interrupt(state, totals)
            replay = self._replay(minute, totals)
            totals.replay_kwh += replay * _H
            element = self._element_heat(state, command, totals)
            totals.hp_kwh += replay * _H + element * _H
            heat = HeatInput(direct_kw=[0.0, element, 0.0, 0.0])
        else:
            aux = self._model.settings.aux_kw
            totals.aux_kwh += aux * _H
            electric = aux
            owed = state.running and self._min_run is not None and state.run_minutes < self._min_run
            if not command.enabled and not owed:
                state = replace(state, running=False, run_minutes=0, off_minutes=state.off_minutes + 1)
            elif command.source == "element" and not owed:
                if state.running:
                    state = replace(state, running=False, run_minutes=0, off_minutes=0)
                element = self._element_heat(state, command, totals)
                electric += element
                heat = HeatInput(direct_kw=[0.0, element, 0.0, 0.0])
                state = replace(state, off_minutes=state.off_minutes + 1)
            else:
                if not owed:
                    state = self._thermostat(state, command, totals)
                if state.running:
                    coil, p = self._coil(state, minute.source_c, totals)
                    electric += p
                    heat = HeatInput(direct_kw=[0.0] * 4, coil=coil)
                    totals.compressor_kwh += p * _H
                    totals.heat_kwh += coil.q_kw * _H
                    totals.run_minutes += 1
                    state = replace(state, run_minutes=state.run_minutes + 1)
                else:
                    state = replace(state, off_minutes=state.off_minutes + 1)
            totals.hp_kwh += electric * _H

        state = replace(state, element_on=element > 0.0)
        plant, draw = step_minute(self._plant, state.plant, heat, minute.draw_kwh)
        totals.requested_kwh += draw.requested_kwh
        totals.delivered_kwh += draw.delivered_kwh
        unmet = draw.unmet_kwh if draw.unmet_kwh > _ROUNDING_KWH else 0.0
        totals.unmet_kwh += unmet
        totals.unmet_minutes += unmet > 0.0
        return replace(state, plant=plant)

    def _thermostat(self, state: ApplianceState, command: StepCommand, totals: QuarterTotals) -> ApplianceState:
        """Start or stop the compressor at the minute's start."""
        temps = state.plant.temps_c
        if state.running:
            done = stop_quantity(self._stop_rule, temps, self._model.settings) >= command.band_high_c
            long_enough = self._min_run is None or state.run_minutes >= self._min_run
            if done and long_enough:
                return replace(state, running=False, run_minutes=0, off_minutes=0)
            return state
        cold = probe_mean(temps, self._model.settings) < command.band_low_c
        if cold and state.off_minutes >= self._min_off:
            totals.starts += 1
            totals.start_minutes.append(self._index)
            totals.backstop_starts += command.fallback
            return replace(state, running=True, run_minutes=0, off_minutes=0)
        return state

    def _coil(self, state: ApplianceState, source_c: float, totals: QuarterTotals) -> tuple[CoilSystem, float]:
        """Compressor power and coil heat for a running minute."""
        temps = state.plant.temps_c
        p, clamped = self._power.predict(temps[self._first], temps[self._second], source_c)
        totals.power_clamp_minutes += clamped
        solved = solve_coils(p, source_c, temps[self._first], temps[self._second], self._cop, self._law, self._model.domain)
        totals.cop_cap_minutes += solved.capped
        totals.domain_clamp_minutes += solved.clamped
        return solved.coil, p
