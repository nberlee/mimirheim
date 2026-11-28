"""The rolling simulation loop: controllers, executor, segments and per-quarter records (ticket 04, step 4e).

Every arm runs the same loop over the recorded quarters (plan 4e, R9, R10):

- A controller returns a ``Schedule`` of timestamped steps at each solve
  (one per quarter). The executor runs the step for the current quarter
  from the newest ``ok`` schedule; a failed solve keeps the previous one;
  past its last step, or with none yet, the fallback is the fallback band
  (B0's band), source compressor, battery 0 kW (spec §8). Each quarter logs
  the provenance (``fresh``, ``last_good``, ``fallback``).
- Ordinary controllers get a ``StepContext`` (visible prices, forecasts,
  the simulated top probe only, run state, battery SOC, the current source
  temperature, their own tank history). A controller declaring perfect
  information gets an ``OracleContext`` with the recorded truth over the
  horizon (arm R).
- Per quarter: the appliance runs its 15 minutes (draws from the trace,
  forecast-filled where missing and flagged; replay power resolved per
  plan R7), the battery follows the step's setpoint, the household
  balances, and the quarter is settled with the run's tariff scenario.
- Segments: a gap longer than one hour ends a segment (spec §13.3); shorter
  gaps are bridged with the fill rules and flagged (spec §14.3). A segment
  starts from the measured probes (interpolated hidden nodes), battery at
  50 % of its usable range, and 24 unscored hours under the fallback band;
  each segment gets its terminal valuation.

This module runs arms; it defines no controller (tickets 05 and 06).
"""

from __future__ import annotations

import time as _time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime, time, timedelta
from statistics import median
from typing import Any, Literal, Protocol

from dhw_benchmark.appliance import Appliance, ApplianceState, MinuteInput, QuarterTotals, StepCommand
from dhw_benchmark.calib_fit import initial_state
from dhw_benchmark.calib_heat import heat_input_valid
from dhw_benchmark.forecasts import LOCAL, SameHourForecaster, price_horizon_end
from dhw_benchmark.harness import Battery
from dhw_benchmark.household import balance, run_battery
from dhw_benchmark.inputs import ActualsRow, TankRow
from dhw_benchmark.model import CalibratedModel
from dhw_benchmark.scoring import QuarterSettlement, TerminalValue, quarter_cost, terminal_value

QUARTER = timedelta(minutes=15)
MINUTE = timedelta(minutes=1)
WARMUP = timedelta(hours=24)
MAX_BRIDGE = timedelta(hours=1)
SOURCE_MAX_AGE = timedelta(hours=24)
REPLAY_LOOKBACK = timedelta(minutes=60)

Provenance = Literal["fresh", "last_good", "fallback", "warmup"]


@dataclass(frozen=True)
class ScheduleStep:
    """One planned quarter.

    Attributes:
        ts: Quarter start.
        band_low_c: Low target.
        band_high_c: High target.
        source: ``compressor`` or ``element``.
        battery_kw: Battery AC setpoint (positive charges).
        planned_temp_c: Planned outlet temperature at the quarter's end, or None.
        planned_heat_kwh: Planned heat into the tank, or None.
        commanded: The band commands heating (a planned heating step or a
            rule's own band). False for a planned arm's non-heating step that
            returns the fallback band: a thermostat start under it is a
            backstop start (spec §13.2).
        enabled: Hot water heating allowed (False: neither source starts;
            ticket 05, T4).
    """

    ts: datetime
    band_low_c: float
    band_high_c: float
    source: Literal["compressor", "element"] = "compressor"
    battery_kw: float = 0.0
    planned_temp_c: float | None = None
    planned_heat_kwh: float | None = None
    commanded: bool = True
    enabled: bool = True


@dataclass(frozen=True)
class Schedule:
    """A controller's answer to one solve.

    Attributes:
        status: ``ok`` or ``failed``.
        steps: Timestamped steps (may be empty when failed).
        stats: Solve statistics (status, wall time, sizes); empty for rules.
    """

    status: Literal["ok", "failed"]
    steps: list[ScheduleStep] = field(default_factory=list)
    stats: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class StepContext:
    """What an ordinary controller may know at a solve (plan R10).

    Attributes:
        solve_time: Quarter start of the solve.
        horizon: Quarter starts of the visible horizon.
        import_price: Retail import price per horizon quarter.
        export_price: Retail export price per horizon quarter.
        other_kw: "Other electricity" forecast per horizon quarter (plan R8).
        pv_kw: PV forecast per horizon quarter.
        draw_kwh: Draw forecast per horizon quarter.
        t_top_c: Simulated outlet temperature now (the only tank observation).
        running: The compressor runs a hot water run now.
        run_minutes: Minutes in the current run.
        off_minutes: Minutes since the compressor last ran.
        soc_kwh: Battery stored energy now.
        source_c: Current source temperature (fallback chain).
        tank_history_kw: The arm's tank electricity history before the solve
            (plan S4).
        published: Every published quarter of the current local day and,
            from 13:00 local, the next one: ``(ts, import, export)``, for
            rules that rank a whole day (B1, spec §15.1).
        day_pv_kw: PV forecast for every quarter of the current local day,
            past quarters included (arm N, ticket 05 T6).
        t_lower_c: The simulated lower probe, only for a controller that
            declares ``observes_lower_probe`` (arm N, spec §23); else None.
    """

    solve_time: datetime
    horizon: list[datetime]
    import_price: list[float]
    export_price: list[float]
    other_kw: list[float]
    pv_kw: list[float]
    draw_kwh: list[float]
    t_top_c: float
    running: bool
    run_minutes: int
    off_minutes: int
    soc_kwh: float
    source_c: float
    tank_history_kw: Mapping[datetime, float]
    published: list[tuple[datetime, float, float]] = field(default_factory=list)
    day_pv_kw: dict[datetime, float] = field(default_factory=dict)
    t_lower_c: float | None = None


@dataclass(frozen=True)
class OracleContext(StepContext):
    """The context of a perfect-information controller (arm R): the recorded truth over the horizon.

    Attributes:
        true_other_kw: Recorded other electricity per horizon quarter.
        true_pv_kw: Recorded PV per horizon quarter.
        true_draw_kwh: Reconstructed draws per horizon quarter.
    """

    true_other_kw: list[float] = field(default_factory=list)
    true_pv_kw: list[float] = field(default_factory=list)
    true_draw_kwh: list[float] = field(default_factory=list)


class Controller(Protocol):
    """An arm's planner or rule."""

    perfect_information: bool

    def decide(self, ctx: StepContext) -> Schedule:
        """Answer one solve.

        Args:
            ctx: The context (an ``OracleContext`` when perfect information).

        Returns:
            The schedule.
        """
        ...


@dataclass
class SimInputs:
    """Everything a run reads, prepared once per scenario.

    Attributes:
        quarters: Every quarter start of the data, in order.
        prices: Retail ``(import, export)`` per quarter (tariff scenario).
        actuals: Recorded household quarters.
        tank: Recorded minutes by start.
        draws: Reconstructed draw heat per quarter (None where missing).
        pv_forecast: PV forecast per quarter.
        other_kw: Recorded other electricity per quarter (base + EV +
            replayed heat pump: space heating, legionella, aux).
        weekly_source_c: Median dhw source temperature per ISO week key.
        overall_source_c: Median over all data.
        scored_start: First scored quarter.
        scored_end: End of scoring (exclusive).
    """

    quarters: list[datetime]
    prices: dict[datetime, tuple[float, float]]
    actuals: dict[datetime, ActualsRow]
    tank: dict[datetime, TankRow]
    draws: dict[datetime, float | None]
    pv_forecast: dict[datetime, float]
    other_kw: dict[datetime, float]
    weekly_source_c: dict[str, float]
    overall_source_c: float
    scored_start: datetime
    scored_end: datetime


@dataclass(frozen=True)
class LoopSettings:
    """Fixed settings of a run.

    Attributes:
        model: The scenario's calibrated model.
        appliance: The appliance.
        battery: The battery.
        fallback_band_c: The fallback band (B0's band).
        import_limit_kw: Grid import limit (exceedances counted).
        export_limit_kw: Grid export limit (exceedances counted).
        reference_cop: Reference COP of the terminal valuation.
    """

    model: CalibratedModel
    appliance: Appliance
    battery: Battery
    fallback_band_c: tuple[float, float]
    import_limit_kw: float
    export_limit_kw: float
    reference_cop: float


@dataclass(frozen=True)
class QuarterRecord:
    """One simulated quarter.

    Attributes:
        ts: Quarter start.
        segment: Segment index.
        scored: Counts towards the result.
        provenance: Where the step came from.
        step: The executed step.
        totals: Appliance totals.
        settlement: Energy and prices.
        soc_kwh: Battery energy at the quarter's end.
        charge_kw: Battery AC charge (quarter mean).
        discharge_kw: Battery AC discharge (quarter mean).
        base_kw: Base load used (bridged where filled).
        ev_kw: EV charging used.
        pv_kw: PV production used.
        t_top_c: Simulated outlet temperature at the quarter's end.
        flags: Fill and limit flags.
        solve_seconds: Wall time of the solve at this quarter, or None.
    """

    ts: datetime
    segment: int
    scored: bool
    provenance: Provenance
    step: ScheduleStep
    totals: QuarterTotals
    settlement: QuarterSettlement
    soc_kwh: float
    charge_kw: float
    discharge_kw: float
    base_kw: float
    ev_kw: float
    pv_kw: float
    t_top_c: float
    flags: tuple[str, ...]
    solve_seconds: float | None


@dataclass
class ArmResult:
    """A run of one arm.

    Attributes:
        quarters: Every simulated quarter.
        terminal: Terminal valuation per segment.
        solves: Solve statistics in order.
        forecaster_fallbacks: Sparse-bin fallbacks per forecaster (plan R6).
        starts: Every compressor and element start: minute, source, scored.
    """

    quarters: list[QuarterRecord] = field(default_factory=list)
    terminal: list[TerminalValue] = field(default_factory=list)
    solves: list[dict[str, Any]] = field(default_factory=list)
    forecaster_fallbacks: dict[str, dict[str, int]] = field(default_factory=dict)
    starts: list[tuple[datetime, str, bool]] = field(default_factory=list)


def _week_key(ts: datetime) -> str:
    year, week, _ = ts.isocalendar()
    return f"{year}-W{week:02d}"


def _tank_minute_ok(row: TankRow | None, aux_kw: float) -> bool:
    """A minute the appliance can simulate: recorded, with a known mode, and legionella heat determinable."""
    if row is None or row.mode is None:
        return False
    return row.mode != "legionella" or heat_input_valid(row, aux_kw)


def segments(inputs: SimInputs, aux_kw: float) -> list[list[datetime]]:
    """Split the quarters into segments (spec §13.3, §14.3; plan R7, S3).

    A quarter is present when its actuals are complete and its price is
    known. Gaps of absent quarters up to one hour are bridged (filled; a
    price is held from the previous quarter); longer gaps end the segment,
    and a gap still open at the end of scoring is bridged when data resumes
    within the hour. More than 60 consecutive minutes that are missing, of unknown
    mode, or legionella with an undeterminable heat input also end it. A
    segment starts at a present quarter whose first minute is usable with
    both probes. Quarters at or after the end of scoring are not simulated.

    Args:
        inputs: The run inputs.
        aux_kw: Calibrated auxiliary power.

    Returns:
        Lists of quarter starts.
    """
    def present(ts: datetime) -> bool:
        a = inputs.actuals.get(ts)
        return a is not None and None not in (a.base_load_kw, a.pv_kw, a.ev_kw) and ts in inputs.prices

    def startable(ts: datetime) -> bool:
        row = inputs.tank.get(ts)
        return (
            present(ts)
            and _tank_minute_ok(row, aux_kw)
            and row is not None
            and row.t_lower_c is not None
            and row.t_top_c is not None
        )

    out: list[list[datetime]] = []
    current: list[datetime] = []
    gap: list[datetime] = []
    bad_minutes = 0
    for ts in inputs.quarters:
        if ts >= inputs.scored_end:
            if current and gap:
                # The whole outage, from its first missing quarter to the next present one,
                # must fit in the bridge limit, even where it straddles the end of scoring.
                resume = next(
                    (gap[0] + k * QUARTER for k in range(1, int(MAX_BRIDGE / QUARTER) + 1)
                     if gap[0] + k * QUARTER >= inputs.scored_end and present(gap[0] + k * QUARTER)),
                    None,
                )
                if resume is not None and resume - gap[0] <= MAX_BRIDGE:
                    current.extend(gap)
            gap = []
            break
        for k in range(15):
            bad_minutes = 0 if _tank_minute_ok(inputs.tank.get(ts + k * MINUTE), aux_kw) else bad_minutes + 1
            if current and bad_minutes > 60:
                out.append(current)
                current, gap = [], []
        if not current:
            if startable(ts) and bad_minutes == 0:
                current = [ts]
            continue
        if present(ts):
            current.extend(gap)
            gap = []
            current.append(ts)
        else:
            gap.append(ts)
            if len(gap) * QUARTER > MAX_BRIDGE:
                out.append(current)
                current, gap = [], []
    if current:
        out.append(current)
    return out


def _source_c(inputs: SimInputs, ts: datetime, last: tuple[datetime, float] | None) -> float:
    """Source temperature by the fallback chain (plan amendment I)."""
    if last is not None and ts - last[0] <= SOURCE_MAX_AGE:
        return last[1]
    return inputs.weekly_source_c.get(_week_key(ts), inputs.overall_source_c)


def _replay_kw(inputs: SimInputs, ts: datetime, row: TankRow | None) -> tuple[float | None, bool]:
    return replay_kw(inputs.tank, ts, row)


def replay_kw(tank: Mapping[datetime, TankRow], ts: datetime, row: TankRow | None) -> tuple[float | None, bool]:
    """Recorded power of a replayed minute, or the previous hour's mean of that mode (plan R7).

    Returns:
        ``(kW or None, filled)``; None when nothing is known (the appliance
        counts it), filled when the previous-hour mean was used.
    """
    if row is None or row.mode not in ("space_heating", "legionella"):
        return None, False
    if row.hp_electric_kw is not None:
        return row.hp_electric_kw, False
    previous = [
        r.hp_electric_kw
        for k in range(1, 61)
        if (r := tank.get(ts - k * MINUTE)) is not None and r.mode == row.mode and r.hp_electric_kw is not None
    ]
    return (sum(previous) / len(previous), True) if previous else (None, False)


def replayed_hp_kw(tank: Mapping[datetime, TankRow], ts: datetime, aux_kw: float) -> float:
    """Mean heat-pump power of a quarter as execution replays it, without the simulated tank.

    Space heating and legionella minutes take the resolved replay power
    (plan R7; 0 when unknown, as the appliance does); every other minute the
    calibrated aux (plan R1). Shared by the forecast history and the oracle.

    Args:
        tank: Recorded minutes.
        ts: Quarter start.
        aux_kw: Calibrated auxiliary power.

    Returns:
        Mean kW over the quarter.
    """
    total = 0.0
    for k in range(15):
        mts = ts + k * MINUTE
        row = tank.get(mts)
        if row is not None and row.mode in ("space_heating", "legionella"):
            value, _ = replay_kw(tank, mts, row)
            total += value if value is not None else 0.0
        else:
            total += aux_kw
    return total / 15.0


def _dense_prices(inputs: SimInputs) -> dict[datetime, tuple[float, float]]:
    """Prices with missing quarters held from the last known one (spec §14.3).

    Never filled backwards from a later price, which could be unpublished
    information; segmentation keeps gaps longer than an hour out.
    """
    out: dict[datetime, tuple[float, float]] = {}
    last: tuple[float, float] | None = None
    for ts in inputs.quarters:
        if ts in inputs.prices:
            last = inputs.prices[ts]
        if last is not None:
            out[ts] = last
    return out


def _field(inputs: SimInputs, ts: datetime, name: str) -> float:
    """A household field, interpolated independently where missing (spec §14.3)."""
    row = inputs.actuals.get(ts)
    value = getattr(row, name) if row is not None else None
    if value is not None:
        return value

    def known(direction: int) -> tuple[datetime, float] | None:
        for k in range(1, 5):
            t = ts + direction * k * QUARTER
            r = inputs.actuals.get(t)
            if r is not None and getattr(r, name) is not None:
                return t, getattr(r, name)
        return None

    before, after = known(-1), known(1)
    if before is None and after is None:
        return 0.0
    if before is None or after is None:
        return (before or after)[1]  # type: ignore[index]
    w = (ts - before[0]) / (after[0] - before[0])
    return before[1] + w * (after[1] - before[1])


class _Resolved:
    """The quantities execution uses, shared with the oracle (plan R10)."""

    def __init__(self, inputs: SimInputs, aux_kw: float) -> None:
        self._inputs = inputs
        self._aux = aux_kw
        self.draw_forecaster = SameHourForecaster({ts: v for ts, v in inputs.draws.items() if v is not None})
        self.other_forecaster = SameHourForecaster(inputs.other_kw)

    def draw(self, ts: datetime) -> tuple[float, bool]:
        value = self._inputs.draws.get(ts)
        if value is not None:
            return value, False
        return self.draw_forecaster.forecast(ts, [ts])[0], True

    def household(self, ts: datetime) -> tuple[float, float, float, bool]:
        names = ("base_load_kw", "ev_kw", "pv_kw")
        row = self._inputs.actuals.get(ts)
        bridged = row is None or any(getattr(row, n) is None for n in names)
        base, ev, pv = (_field(self._inputs, ts, n) for n in names)
        return base, ev, pv, bridged

    def other(self, ts: datetime) -> float:
        """Base load + EV + the heat-pump power execution replays (plan R1, R7, R10)."""
        base, ev, _, _ = self.household(ts)
        return base + ev + replayed_hp_kw(self._inputs.tank, ts, self._aux)


def _tank_seed(inputs: SimInputs, aux_kw: float) -> dict[datetime, float]:
    """Recorded tank electricity before scoring, without aux; explicit zeros for idle quarters (plan S4)."""
    seed: dict[datetime, float] = {}
    for ts in inputs.quarters:
        if ts >= inputs.scored_start:
            break
        rows = [inputs.tank.get(ts + k * MINUTE) for k in range(15)]
        if not any(r is not None for r in rows):
            continue
        kw = 0.0
        for r in rows:
            if r is not None and r.mode == "dhw" and r.hp_electric_kw is not None:
                kw += max(0.0, r.hp_electric_kw - aux_kw)
        seed[ts] = kw / 15.0
    return seed


def run_arm(controller: Controller, inputs: SimInputs, settings: LoopSettings) -> ArmResult:
    """Run one arm over every segment, up to the end of scoring.

    Args:
        controller: The arm.
        inputs: The run inputs.
        settings: Fixed settings.

    Returns:
        The arm's quarters, terminal valuations, solve statistics and
        forecaster fallbacks.
    """
    result = ArmResult()
    aux = settings.model.settings.aux_kw
    resolved = _Resolved(inputs, aux)
    prices = _dense_prices(inputs)
    tank_history = _tank_seed(inputs, aux)
    low, high = settings.fallback_band_c
    plant = settings.model.params.plant(settings.model.settings)
    battery = settings.battery
    last_source: tuple[datetime, float] | None = None

    def observe(mts: datetime) -> TankRow | None:
        nonlocal last_source
        row = inputs.tank.get(mts)
        if row is not None and row.compressor_on and row.brine_in_c is not None:
            last_source = (mts, row.brine_in_c)
        return row

    for index, segment in enumerate(segments(inputs, aux)):
        reset = getattr(controller, "reset", None)
        if callable(reset):
            reset()
        first = inputs.tank[segment[0]]
        state = ApplianceState(plant=initial_state(first, settings.model.settings), running=False, run_minutes=0,
                               off_minutes=10**6)
        soc = battery.min_soc_kwh + 0.5 * (battery.capacity_kwh - battery.min_soc_kwh)
        good: Schedule | None = None
        settled: list[QuarterSettlement] = []
        warm_until = segment[0] + WARMUP
        for ts in segment:
            flags: list[str] = []
            warmup = ts < warm_until
            first_row = observe(ts)  # readings at the solve instant are known to the planner
            source_now = _source_c(inputs, ts, last_source)
            solve_seconds = None
            if warmup:
                step, provenance = ScheduleStep(ts, low, high), "warmup"
            else:
                ctx = _context(controller, inputs, prices, resolved, ts, state, soc, source_now,
                               {t: v for t, v in tank_history.items() if t < ts}, settings.model.settings.lower_node)
                started = _time.perf_counter()
                schedule = controller.decide(ctx)
                solve_seconds = _time.perf_counter() - started
                result.solves.append({"ts": ts.isoformat(), "status": schedule.status, "seconds": solve_seconds,
                                      **schedule.stats})
                fresh = schedule.status == "ok"
                if fresh:
                    good = schedule
                step_now = next((s for s in good.steps if s.ts == ts), None) if good else None
                if step_now is None:
                    step, provenance = ScheduleStep(ts, low, high, commanded=False), "fallback"
                else:
                    step, provenance = step_now, ("fresh" if fresh else "last_good")
            command = StepCommand(step.band_low_c, step.band_high_c, step.source,
                                  fallback=provenance in ("fallback", "warmup") or not step.commanded,
                                  enabled=step.enabled)
            draw, filled = resolved.draw(ts)
            if filled:
                flags.append("draw_forecast_fill")
            minutes = []
            for k in range(15):
                mts = ts + k * MINUTE
                row = first_row if k == 0 else observe(mts)
                replay, replay_filled = _replay_kw(inputs, mts, row)
                if replay_filled and "replay_filled" not in flags:
                    flags.append("replay_filled")
                if row is None and "minute_missing" not in flags:
                    flags.append("minute_missing")
                minutes.append(MinuteInput(row=row, source_c=_source_c(inputs, mts, last_source), draw_kwh=draw / 15.0,
                                           replay_kw=replay))
            state, totals = settings.appliance.run_quarter(state, command, minutes)
            scored_now = (not warmup) and inputs.scored_start <= ts < inputs.scored_end
            result.starts.extend((ts + m * MINUTE, "compressor", scored_now) for m in totals.start_minutes)
            result.starts.extend((ts + m * MINUTE, "element", scored_now) for m in totals.element_start_minutes)
            base, ev, pv, bridged = resolved.household(ts)
            if bridged:
                flags.append("bridged")
            if ts not in inputs.prices:
                flags.append("price_held")
            hp_kw = totals.hp_kwh * 4.0
            batt = run_battery(battery, soc, step.battery_kw)
            soc = batt.soc_kwh
            bal = balance(base, ev, pv, hp_kw, batt.charge_kw, batt.discharge_kw)
            if bal.import_kw > settings.import_limit_kw or bal.export_kw > settings.export_limit_kw:
                flags.append("grid_limit_exceeded")
            if batt.limited:
                flags.append("battery_limited")
            imp, exp = prices[ts]
            settlement = quarter_cost(ts, bal.import_kw, bal.export_kw, imp, exp)
            scored = (not warmup) and inputs.scored_start <= ts < inputs.scored_end
            if scored:
                settled.append(settlement)
            if ts >= inputs.scored_start:
                tank_history[ts] = totals.compressor_kwh * 4.0 + totals.element_kwh * 4.0
            result.quarters.append(
                QuarterRecord(
                    ts, index, scored, provenance, step, totals, settlement, soc, batt.charge_kw, batt.discharge_kw,
                    base, ev, pv, state.plant.temps_c[3], tuple(flags), solve_seconds,
                )
            )
        if settled:
            mean_import = sum(s.import_price for s in settled) / len(settled)
            result.terminal.append(terminal_value(state.plant.temps_c, plant.volumes_l, soc, battery, mean_import,
                                                  settings.reference_cop))
    result.forecaster_fallbacks = {
        "draw": dict(resolved.draw_forecaster.fallbacks),
        "other": dict(resolved.other_forecaster.fallbacks),
    }
    return result


def _context(
    controller: Controller,
    inputs: SimInputs,
    prices: Mapping[datetime, tuple[float, float]],
    resolved: _Resolved,
    ts: datetime,
    state: ApplianceState,
    soc: float,
    source_c: float,
    tank_history: Mapping[datetime, float],
    lower_node: int,
) -> StepContext:
    """The context of a solve at ``ts``."""
    end = price_horizon_end(ts)
    horizon = [q for q in inputs.quarters if ts <= q < end and q in prices]
    local_midnight = _today_midnight(ts)
    published = [(q, prices[q][0], prices[q][1]) for q in inputs.quarters if local_midnight <= q < end and q in prices]
    common: dict[str, Any] = dict(
        solve_time=ts,
        horizon=horizon,
        import_price=[prices[q][0] for q in horizon],
        export_price=[prices[q][1] for q in horizon],
        other_kw=resolved.other_forecaster.forecast(ts, horizon),
        pv_kw=[inputs.pv_forecast.get(q, 0.0) for q in horizon],
        draw_kwh=resolved.draw_forecaster.forecast(ts, horizon),
        t_top_c=state.plant.temps_c[3],
        running=state.running,
        run_minutes=state.run_minutes,
        off_minutes=state.off_minutes,
        soc_kwh=soc,
        source_c=source_c,
        tank_history_kw=tank_history,
        published=published,
        day_pv_kw={
            q: inputs.pv_forecast.get(q, 0.0)
            for q in inputs.quarters
            if local_midnight <= q < local_midnight + timedelta(hours=25) and _today_midnight(q) == local_midnight
        },
        t_lower_c=(
            state.plant.temps_c[lower_node] if getattr(controller, "observes_lower_probe", False) else None
        ),
    )
    if not getattr(controller, "perfect_information", False):
        return StepContext(**common)
    full = [q for q in inputs.quarters if ts <= q < ts + timedelta(hours=48) and q in prices]
    truth_other = [resolved.other(q) for q in full]
    truth_pv = [resolved.household(q)[2] for q in full]
    truth_draw = [resolved.draw(q)[0] for q in full]
    common.update(
        horizon=full,
        import_price=[prices[q][0] for q in full],
        export_price=[prices[q][1] for q in full],
        other_kw=truth_other,
        pv_kw=truth_pv,
        draw_kwh=truth_draw,
    )
    return OracleContext(**common, true_other_kw=truth_other, true_pv_kw=truth_pv, true_draw_kwh=truth_draw)


def _today_midnight(ts: datetime) -> datetime:
    """UTC instant of local midnight at the start of ``ts``'s local day."""
    local = ts.astimezone(LOCAL)
    return datetime.combine(local.date(), time(0), tzinfo=LOCAL).astimezone(UTC)


def source_medians(rows: Sequence[TankRow]) -> tuple[dict[str, float], float]:
    """Median dhw source temperature per ISO week and overall (plan amendment I).

    Args:
        rows: Minute rows.

    Returns:
        ``(per week key, overall)``; overall 10 C without readings.
    """
    weekly: dict[str, list[float]] = {}
    for r in rows:
        if r.mode == "dhw" and r.compressor_on and r.brine_in_c is not None:
            weekly.setdefault(_week_key(r.ts), []).append(r.brine_in_c)
    every = [v for vs in weekly.values() for v in vs]
    return {k: float(median(v)) for k, v in weekly.items()}, (float(median(every)) if every else 10.0)
