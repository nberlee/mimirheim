"""Unit tests for scripts/dhw_benchmark/loop.py: the rolling loop with trivial controllers on synthetic data."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta

import pytest

from dhw_benchmark.appliance import Appliance
from dhw_benchmark.calib_fit import FitSettings, FourNodeParams
from dhw_benchmark.compressor import PowerModel
from dhw_benchmark.harness import Battery
from dhw_benchmark.inputs import ActualsRow, TankRow
from dhw_benchmark.loop import (
    LoopSettings,
    OracleContext,
    Schedule,
    ScheduleStep,
    SimInputs,
    StepContext,
    run_arm,
    segments,
)
from dhw_benchmark.model import CalibratedModel

T0 = datetime(2026, 11, 1, 0, 0, tzinfo=UTC)
Q = timedelta(minutes=15)
M = timedelta(minutes=1)
PARAMS = FourNodeParams(0.5, 0.6, 1.2, 0.01, 0.02, 0.0024, 0.0026, 4.2, 0.08, -0.12)
MODEL = CalibratedModel(params=PARAMS, settings=FitSettings(18.0, 12.0, 0.05, "A", 0), domain=None)
POWER = PowerModel("first", (1.4, 0.02, 0.03), {"t_first": (10.0, 70.0), "source": (0.0, 20.0)}, (0.5, 2.5))
BATTERY = Battery(50.0, 10.0, 8.6, 8.6, 0.95, 0.95, 0.04)


def _settings() -> LoopSettings:
    appliance = Appliance(MODEL, POWER, 6.2, 5, None, "tank_a_mean", 40.0)
    return LoopSettings(MODEL, appliance, BATTERY, (40.0, 46.0), 17.25, 17.25, 3.0)


def _inputs(days: float = 2.0, gap: tuple[int, int] | None = None, sh: range | None = None,
            legionella: range | None = None) -> SimInputs:
    """Synthetic data: flat load, a little PV at noon, a draw every few hours, recorded idle minutes."""
    n = int(days * 96)
    quarters = [T0 + i * Q for i in range(n)]
    skip = set(range(*gap)) if gap else set()
    prices, actuals, tank, draws, pv, other = {}, {}, {}, {}, {}, {}
    for i, ts in enumerate(quarters):
        if i in skip:
            continue
        prices[ts] = (0.30 if ts.hour in (17, 18) else 0.20, 0.05)
        noon = 2.0 if 11 <= ts.hour < 14 else 0.0
        actuals[ts] = ActualsRow(ts=ts, base_load_kw=0.4, pv_kw=noon, ev_kw=0.0, outdoor_temp_c=8.0)
        draws[ts] = 0.6 if ts.hour in (7, 21) and ts.minute == 0 else 0.0
        pv[ts] = noon
        other[ts] = 0.45
        for k in range(15):
            m = 15 * i + k
            mode = "space_heating" if sh and m in sh else "legionella" if legionella and m in legionella else "idle"
            hp = 2.4 if mode == "space_heating" else 7.0 if mode == "legionella" else 0.05
            tank[ts + k * M] = TankRow(ts=ts + k * M, t_top_c=48.0, t_lower_c=30.0, hp_electric_kw=hp, mode=mode,
                                       compressor_on=mode != "idle", element_kw=6.2 if mode == "legionella" else 0.0,
                                       brine_in_c=10.0 if mode != "idle" else None)
    return SimInputs(quarters, prices, actuals, tank, draws, pv, other, {}, 10.0,
                     scored_start=T0 + timedelta(hours=24), scored_end=T0 + timedelta(days=days))


class FixedBand:
    """A trivial controller: one band for every step, optional battery setpoint."""

    perfect_information = False

    def __init__(self, low: float = 40.0, high: float = 46.0, battery_kw: float = 0.0, fail_after: int | None = None):
        self.low, self.high, self.battery_kw, self.fail_after = low, high, battery_kw, fail_after
        self.calls: list[StepContext] = []

    def decide(self, ctx: StepContext) -> Schedule:
        self.calls.append(ctx)
        if self.fail_after is not None and len(self.calls) > self.fail_after:
            return Schedule("failed")
        steps = [ScheduleStep(q, self.low, self.high, battery_kw=self.battery_kw) for q in ctx.horizon[:8]]
        return Schedule("ok", steps, {"solver": "rule"})


def test_the_energy_balance_closes_every_quarter() -> None:
    """Import - export = base + EV - PV + heat pump + charge - discharge, per quarter."""
    inputs = _inputs()
    result = run_arm(FixedBand(battery_kw=1.0), inputs, _settings())
    for r in result.quarters:
        hp = r.totals.hp_kwh * 4.0
        net = (r.settlement.import_kwh - r.settlement.export_kwh) * 4.0
        assert net == pytest.approx(r.base_kw + r.ev_kw - r.pv_kw + hp + r.charge_kw - r.discharge_kw)
        assert r.base_kw == inputs.actuals[r.ts].base_load_kw
    assert len(result.quarters) == 192
    assert any(r.charge_kw > 0.0 for r in result.quarters if r.provenance != "warmup")


def test_warmup_is_unscored_and_runs_the_fallback_band() -> None:
    """The first 24 hours of a segment are warm-up: fallback band, not scored, no solve."""
    controller = FixedBand(low=30.0, high=35.0)
    result = run_arm(controller, _inputs(), _settings())
    warm = [r for r in result.quarters if r.provenance == "warmup"]
    assert len(warm) == 96 and not any(r.scored for r in warm)
    assert all((r.step.band_low_c, r.step.band_high_c) == (40.0, 46.0) for r in warm)
    assert len(controller.calls) == 96


def test_prices_are_visible_only_up_to_the_published_horizon() -> None:
    """Spec §2: before 13:00 local the horizon ends at local midnight."""
    controller = FixedBand()
    run_arm(controller, _inputs(days=3.0), _settings())
    ctx = controller.calls[0]  # solve at 2026-11-02 00:00 UTC = 01:00 local
    assert ctx.horizon[-1] < datetime(2026, 11, 2, 23, 0, tzinfo=UTC)
    assert all(ctx.solve_time <= q for q in ctx.horizon)


def test_a_failed_solve_keeps_the_last_good_schedule_then_falls_back() -> None:
    """Spec §8: last good steps while they last, then the fallback band."""
    controller = FixedBand(low=41.0, high=47.0, fail_after=1)
    result = run_arm(controller, _inputs(), _settings())
    after = [r for r in result.quarters if r.provenance != "warmup"]
    assert after[0].provenance == "fresh"
    assert [r.provenance for r in after[1:8]] == ["last_good"] * 7
    assert after[8].provenance == "fallback" and after[8].step.band_high_c == 46.0


def test_a_long_gap_splits_segments_and_a_short_one_is_bridged() -> None:
    """More than one hour missing ends a segment; up to one hour is bridged and flagged."""
    long_gap = _inputs(days=3.0, gap=(150, 160))
    assert len(segments(long_gap, 0.05)) == 2
    short = _inputs(days=3.0, gap=(150, 153))
    assert len(segments(short, 0.05)) == 1
    result = run_arm(FixedBand(), short, _settings())
    bridged = [r for r in result.quarters if "bridged" in r.flags]
    assert len(bridged) == 3


def test_legionella_and_space_heating_replay_identically_for_any_controller() -> None:
    """The replayed electricity does not depend on the arm."""
    inputs = _inputs(sh=range(1600, 1700), legionella=range(2000, 2030))
    a = run_arm(FixedBand(40.0, 46.0), inputs, _settings())
    b = run_arm(FixedBand(30.0, 35.0), inputs, _settings())
    replay_a = [r.totals.replay_kwh for r in a.quarters]
    replay_b = [r.totals.replay_kwh for r in b.quarters]
    assert replay_a == pytest.approx(replay_b) and sum(replay_a) > 0.0


def test_only_a_perfect_information_controller_gets_the_oracle_context() -> None:
    """Plan R10: the truth is passed only to a controller that declares perfect information."""
    ordinary, oracle = FixedBand(), FixedBand()
    oracle.perfect_information = True
    run_arm(ordinary, _inputs(), _settings())
    run_arm(oracle, _inputs(), _settings())
    assert not isinstance(ordinary.calls[0], OracleContext)
    assert isinstance(oracle.calls[0], OracleContext)


def test_each_segment_gets_a_terminal_valuation() -> None:
    """Spec §12.6 per segment with scored quarters."""
    result = run_arm(FixedBand(), _inputs(days=3.0, gap=(150, 160)), _settings())
    assert len(result.terminal) >= 1
    assert all(t.battery_kwh >= 0.0 and t.tank_heat_kwh >= 0.0 for t in result.terminal)



def test_the_simulation_stops_at_the_end_of_scoring() -> None:
    """Finding 1: nothing after scored_end is simulated, so the terminal state is the scored end."""
    inputs = _inputs(days=3.0)
    inputs.scored_end = T0 + timedelta(days=2)
    result = run_arm(FixedBand(battery_kw=2.0), inputs, _settings())
    assert max(r.ts for r in result.quarters) < inputs.scored_end
    assert result.terminal[0].battery_kwh == pytest.approx(result.quarters[-1].soc_kwh - BATTERY.min_soc_kwh)


def test_more_than_an_hour_of_unknown_mode_ends_the_segment() -> None:
    """R7, S3: 61+ minutes of rows with unknown mode split the segment and restart warm-up."""
    inputs = _inputs(days=3.0)
    for k in range(2400, 2470):
        ts = T0 + k * M
        inputs.tank[ts] = inputs.tank[ts].model_copy(update={"mode": None})
    assert len(segments(inputs, 0.05)) == 2
    for k in range(2400, 2470):
        ts = T0 + k * M
        inputs.tank[ts] = inputs.tank[ts].model_copy(update={"mode": "idle"})
    for k in range(2400, 2450):
        ts = T0 + k * M
        inputs.tank[ts] = inputs.tank[ts].model_copy(update={"mode": None})
    assert len(segments(inputs, 0.05)) == 1


def test_a_missing_price_is_held_in_the_horizon_and_in_settlement() -> None:
    """Finding 3: the planner's horizon has no hole; the held price settles the quarter, flagged."""
    inputs = _inputs()
    hole = T0 + timedelta(hours=30)
    held = inputs.prices.pop(hole)
    controller = FixedBand()
    result = run_arm(controller, inputs, _settings())
    ctx = next(c for c in controller.calls if c.solve_time == hole - Q)
    assert hole in ctx.horizon
    record = next(r for r in result.quarters if r.ts == hole)
    assert "price_held" in record.flags and record.provenance == "fresh"
    assert record.settlement.import_price == inputs.prices[hole - Q][0]  # held from the previous quarter
    assert held is not None


def test_tank_history_is_cut_at_the_solve_time_and_seeded_with_zeros() -> None:
    """Findings 4 and 5: no future history; idle quarters count as zero, element-only dhw counts."""
    inputs = _inputs(days=3.0)
    inputs.scored_start = T0 + timedelta(days=2)
    element_minute = T0 + timedelta(hours=26)
    inputs.tank[element_minute] = inputs.tank[element_minute].model_copy(
        update={"mode": "dhw", "compressor_on": False, "element_kw": 6.2, "hp_electric_kw": 6.25})
    controller = FixedBand()
    run_arm(controller, inputs, _settings())
    ctx = controller.calls[0]
    assert all(t < ctx.solve_time for t in ctx.tank_history_kw)
    assert ctx.tank_history_kw[T0] == 0.0
    later = next(c for c in controller.calls if c.solve_time > element_minute + Q)
    assert later.tank_history_kw[element_minute] == pytest.approx((6.25 - 0.05) / 15.0)


def test_a_start_under_an_uncommanded_planned_band_is_a_backstop_start() -> None:
    """Finding 6: a successful plan that returns the fallback band for a non-heating step."""

    class NoHeat(FixedBand):
        def decide(self, ctx: StepContext) -> Schedule:
            steps = [ScheduleStep(q, 40.0, 46.0, commanded=False) for q in ctx.horizon[:4]]
            return Schedule("ok", steps)

    inputs = _inputs()
    for ts, row in inputs.tank.items():
        inputs.tank[ts] = row.model_copy(update={"t_lower_c": 25.0, "t_top_c": 38.0})
    result = run_arm(NoHeat(), inputs, _settings())
    planned = [r for r in result.quarters if r.provenance == "fresh"]
    assert sum(r.totals.backstop_starts for r in planned) == sum(r.totals.starts for r in planned)


def test_bridging_fills_each_missing_field_independently() -> None:
    """Finding 7: a missing base load is interpolated; the recorded EV charging stays."""
    inputs = _inputs()
    ts = T0 + timedelta(hours=30)
    inputs.actuals[ts] = inputs.actuals[ts].model_copy(update={"base_load_kw": None, "ev_kw": 7.0})
    result = run_arm(FixedBand(), inputs, _settings())
    record = next(r for r in result.quarters if r.ts == ts)
    assert record.ev_kw == 7.0 and record.base_kw == pytest.approx(0.4) and "bridged" in record.flags


def test_the_oracle_sees_the_same_filled_draws_as_execution() -> None:
    """Finding 8: a missing draw is forecast-filled for execution and for the oracle alike."""
    inputs = _inputs()
    hole = T0 + timedelta(hours=31)
    inputs.draws[hole] = None
    oracle = FixedBand()
    oracle.perfect_information = True
    run_arm(oracle, inputs, _settings())
    ctx = next(c for c in oracle.calls if c.solve_time == hole - Q)
    assert isinstance(ctx, OracleContext)
    filled = ctx.true_draw_kwh[ctx.horizon.index(hole)]
    assert filled == ctx.draw_kwh[ctx.horizon.index(hole)]


def test_the_whole_published_day_is_visible() -> None:
    """Finding 9: B1 ranks the full local day; earlier quarters of today are in ``published``."""
    controller = FixedBand()
    run_arm(controller, _inputs(), _settings())
    ctx = next(c for c in controller.calls if c.solve_time.hour == 9)
    assert ctx.published[0][0] < ctx.solve_time
    assert {q for q, _, _ in ctx.published} >= set(ctx.horizon)


def test_fill_diagnostics_are_kept() -> None:
    """Finding 11: a filled replay power is flagged; forecaster fallbacks are returned."""
    inputs = _inputs(sh=range(1600, 1700))
    gap_minute = T0 + 1650 * M
    inputs.tank[gap_minute] = inputs.tank[gap_minute].model_copy(update={"hp_electric_kw": None})
    result = run_arm(FixedBand(), inputs, _settings())
    record = next(r for r in result.quarters if r.ts <= gap_minute < r.ts + Q)
    assert "replay_filled" in record.flags
    assert set(result.forecaster_fallbacks) == {"draw", "other"}



def test_the_planner_sees_the_source_reading_of_the_solve_instant() -> None:
    """Finding 10: a pump-on reading at the solve minute is in the context."""
    inputs = _inputs()
    solve = T0 + timedelta(hours=30)
    for k in range(-5, 0):
        t = solve + k * M
        inputs.tank[t] = inputs.tank[t].model_copy(update={"compressor_on": True, "mode": "space_heating",
                                                          "brine_in_c": 10.0})
    inputs.tank[solve] = inputs.tank[solve].model_copy(update={"compressor_on": True, "mode": "space_heating",
                                                              "brine_in_c": 8.0})
    controller = FixedBand()
    run_arm(controller, inputs, _settings())
    assert next(c for c in controller.calls if c.solve_time == solve).source_c == 8.0



def test_a_long_price_outage_splits_and_leading_gaps_are_not_filled_from_the_future() -> None:
    """Re-review 1: two hours without prices end the segment; no price is taken from later quarters."""
    inputs = _inputs(days=3.0)
    for k in range(150, 160):
        inputs.prices.pop(T0 + k * Q)
    assert len(segments(inputs, 0.05)) == 2
    early = _inputs()
    for k in range(4):
        early.prices.pop(T0 + k * Q)
    first_segment = segments(early, 0.05)[0]
    assert first_segment[0] == T0 + 4 * Q


def test_a_short_gap_at_the_end_of_scoring_is_bridged_when_data_resumes() -> None:
    """Re-review 2: the last scored quarters are interpolated, not dropped."""
    inputs = _inputs(days=3.0)
    inputs.scored_end = T0 + timedelta(days=2)
    for k in range(1, 4):
        ts = inputs.scored_end - k * Q
        inputs.actuals[ts] = inputs.actuals[ts].model_copy(update={"base_load_kw": None})
    last = segments(inputs, 0.05)[-1][-1]
    assert last == inputs.scored_end - Q


def test_the_oracle_other_electricity_uses_the_replay_execution_uses() -> None:
    """Re-review 3: an unknown space-heating power counts 0 in the oracle, as in the appliance."""
    from dhw_benchmark.loop import _Resolved

    inputs = _inputs(sh=range(1650, 1665))
    q = T0 + 110 * Q
    for k in range(15):
        inputs.tank[q + k * M] = inputs.tank[q + k * M].model_copy(update={"hp_electric_kw": None})
    for k in range(1, 61):
        before = q - k * M
        if inputs.tank[before].mode == "space_heating":
            inputs.tank[before] = inputs.tank[before].model_copy(update={"hp_electric_kw": None})
    resolved = _Resolved(inputs, 0.05)
    assert resolved.other(q) == pytest.approx(0.4 + 0.0)



def test_an_outage_straddling_the_end_of_scoring_counts_as_one_gap() -> None:
    """Re-review: 23:00-00:30 missing with scoring ending at 00:00 is 105 minutes: not bridged."""
    inputs = _inputs(days=3.0)
    inputs.scored_end = T0 + timedelta(days=2)
    for k in range(-4, 3):  # 4 quarters before, 3 after scored_end missing; resumes at +45 min
        ts = inputs.scored_end + k * Q
        inputs.actuals[ts] = inputs.actuals[ts].model_copy(update={"base_load_kw": None})
    last = segments(inputs, 0.05)[-1][-1]
    assert last == inputs.scored_end - 5 * Q
    short = _inputs(days=3.0)
    short.scored_end = T0 + timedelta(days=2)
    for k in range(-2, 1):  # 30 min before and 15 min after: 45 minutes, bridged
        ts = short.scored_end + k * Q
        short.actuals[ts] = short.actuals[ts].model_copy(update={"base_load_kw": None})
    assert segments(short, 0.05)[-1][-1] == short.scored_end - Q


def test_rule_arm_context_fields_and_reset() -> None:
    """T5, T6, T8: the lower probe only for an observing controller, the whole local day's PV,
    and reset() at each segment start."""

    class Observer(FixedBand):
        observes_lower_probe = True

        def __init__(self) -> None:
            super().__init__()
            self.resets = 0

        def reset(self) -> None:
            self.resets += 1

    plain, observer = FixedBand(), Observer()
    run_arm(plain, _inputs(), _settings())
    run_arm(observer, _inputs(days=3.0, gap=(150, 160)), _settings())
    assert plain.calls[0].t_lower_c is None and observer.calls[0].t_lower_c is not None
    assert observer.resets == 2
    ctx = next(c for c in observer.calls if c.solve_time.hour >= 12)
    assert min(ctx.day_pv_kw) < ctx.solve_time and len(ctx.day_pv_kw) in (92, 96, 100)


def test_starts_are_logged_with_their_minute() -> None:
    """T10: every start appears in the result with its minute and scored flag."""
    inputs = _inputs()
    for ts, row in inputs.tank.items():
        inputs.tank[ts] = row.model_copy(update={"t_lower_c": 25.0, "t_top_c": 38.0})
    result = run_arm(FixedBand(), inputs, _settings())
    assert result.starts and all(kind in ("compressor", "element") for _, kind, _ in result.starts)
    assert sum(r.totals.starts for r in result.quarters) == sum(1 for _, k, _ in result.starts if k == "compressor")
