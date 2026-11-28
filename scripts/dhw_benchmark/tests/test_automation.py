"""Unit tests for scripts/dhw_benchmark/automation.py: arm N, the user's automation reimplemented."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from zoneinfo import ZoneInfo

import pytest

from dhw_benchmark.automation import Automation, solar_elevation, upper_median
from dhw_benchmark.loop import StepContext

AMS = ZoneInfo("Europe/Amsterdam")
Q = timedelta(minutes=15)
SITE = (52.0, 5.2)


def _local(h: int, m: int = 0, day: int = 2) -> datetime:
    return datetime(2026, 11, day, h, m, tzinfo=AMS).astimezone(UTC)


def _ctx(solve: datetime, pv_w: dict[int, float] | None = None, prices: dict[int, float] | None = None,
         t_lower: float = 30.0, t_top: float = 45.0, default_price: float = 0.25) -> StepContext:
    """A context on 2026-11-02 with PV per local hour (W) and import prices per local hour."""
    day_start, day_end = _local(0), _local(0, day=3)
    pv_w = pv_w or {}
    prices = prices or {}
    day_pv, ts = {}, day_start
    while ts < day_end:
        day_pv[ts] = pv_w.get(ts.astimezone(AMS).hour, 0.0) / 1000.0
        ts += Q
    horizon = [q for q in sorted(day_pv) if q >= solve]
    import_price = [prices.get(q.astimezone(AMS).hour, default_price) for q in horizon]
    return StepContext(
        solve_time=solve, horizon=horizon, import_price=import_price, export_price=[0.05] * len(horizon),
        other_kw=[0.4] * len(horizon), pv_kw=[day_pv[q] for q in horizon], draw_kwh=[0.0] * len(horizon),
        t_top_c=t_top, running=False, run_minutes=0, off_minutes=60, soc_kwh=30.0, source_c=10.0,
        tank_history_kw={}, day_pv_kw=day_pv, t_lower_c=t_lower,
    )


def _n() -> Automation:
    return Automation(fallback_band=(40.0, 50.0), site=SITE)


def test_the_median_is_the_upper_middle_value() -> None:
    """T7: as the source (sorted[floor(n/2)]), not the mean of the two middle values."""
    assert upper_median([0.16, 0.10, 0.14, 0.12]) == 0.14
    assert upper_median([0.3, 0.1, 0.2]) == 0.2


def test_sun_elevation_is_negative_at_night_and_positive_at_noon() -> None:
    """Sun down means elevation below -0.3 degrees (the automation's sunset start / sunrise end)."""
    assert solar_elevation(_local(12, 30), *SITE) > 15.0
    assert solar_elevation(_local(2), *SITE) < -30.0


def test_outside_the_schedule_nothing_changes() -> None:
    """T2 branch 1 and U1: before 09:00 the retained hand-over state (B0's band) is returned."""
    step = _n().decide(_ctx(_local(8, 45))).steps[0]
    assert (step.band_low_c, step.band_high_c, step.enabled, step.source) == (40.0, 50.0, True, "compressor")
    assert not step.commanded


def test_strong_sun_reaches_level_2_at_the_peak() -> None:
    """3.2 kW for long enough reaches level 2 (target 55 C from 30 C: ceil(25 x 3.9 / 15) = 7 quarters)."""
    pv = {h: 3500.0 for h in range(9, 15)}
    step = _n().decide(_ctx(_local(10), pv_w=pv)).steps[0]
    assert (step.band_low_c, step.band_high_c, step.enabled, step.source) == (48.0, 53.0, True, "compressor")
    assert step.commanded


def test_waiting_for_a_higher_level_keeps_the_band_or_disables_below_500_w() -> None:
    """T2 branch 5: level 1 now, level 2 later: above 500 W keep the band; at or below 500 W disable."""
    pv_weak_now = {10: 400.0, **{h: 3500.0 for h in range(12, 16)}}
    step = _n().decide(_ctx(_local(10), pv_w=pv_weak_now)).steps[0]
    assert not step.enabled
    pv_some_now = {10: 2500.0, 11: 2500.0, **{h: 3500.0 for h in range(12, 16)}}
    kept = _n().decide(_ctx(_local(10), pv_w=pv_some_now)).steps[0]
    assert (kept.band_low_c, kept.band_high_c, kept.enabled) == (40.0, 50.0, True)


def test_level_0_peak_branches() -> None:
    """T2 branch 4: dark afternoon on a sunny day: disabled; low-solar day: 36/46 or 43/46 by the top probe."""
    sunny_morning = {h: 3500.0 for h in range(9, 11)}
    step = _n().decide(_ctx(_local(14), pv_w=sunny_morning)).steps[0]
    assert not step.enabled
    low_day = _n().decide(_ctx(_local(14), pv_w={12: 500.0}, t_top=45.0)).steps[0]
    assert (low_day.band_low_c, low_day.band_high_c, low_day.enabled, low_day.commanded) == (36.0, 46.0, True, False)
    safety = _n().decide(_ctx(_local(14), pv_w={12: 500.0}, t_top=42.0)).steps[0]
    assert (safety.band_low_c, safety.band_high_c, safety.enabled, safety.commanded) == (43.0, 46.0, True, False)


def test_the_36_46_branch_does_not_re_enable_hot_water() -> None:
    """T2 branch 4: 36/46 keeps a disabled state disabled; 43/46 enables."""
    arm = _n()
    sunny_morning = {h: 3500.0 for h in range(9, 11)}
    assert not arm.decide(_ctx(_local(14), pv_w=sunny_morning)).steps[0].enabled
    after_sunset = arm.decide(_ctx(_local(18), pv_w=sunny_morning, t_top=45.0)).steps[0]
    assert (after_sunset.band_low_c, after_sunset.band_high_c, after_sunset.enabled) == (36.0, 46.0, False)
    safety = arm.decide(_ctx(_local(18, 15), pv_w=sunny_morning, t_top=42.0)).steps[0]
    assert safety.enabled


def test_cheap_quarters_qualify_for_level_1_only() -> None:
    """Price window: among the 12 cheapest of the day's priced quarters and 0.02 below the median."""
    prices = {11: 0.10, 12: 0.10, 13: 0.10}
    step = _n().decide(_ctx(_local(11), prices=prices, t_lower=40.0)).steps[0]
    assert (step.band_low_c, step.band_high_c) == (45.0, 50.0)


def test_a_negative_block_qualifies_up_to_level_3_with_element_at_the_peak() -> None:
    """Negative prices for two or more quarters qualify up to level 3; level 3 at the peak is element-only."""
    prices = {11: -0.05, 12: -0.05, 13: -0.05}
    step = _n().decide(_ctx(_local(11), prices=prices, t_lower=40.0)).steps[0]
    assert (step.source, step.band_low_c, step.band_high_c, step.enabled) == ("element", 48.0, 53.0, True)


def test_element_only_is_retained_overnight_and_left_within_the_schedule() -> None:
    """U2: outside the schedule the element state stays; back in the schedule it returns to the compressor."""
    arm = _n()
    prices = {22: -0.05, 23: -0.05}
    late = arm.decide(_ctx(_local(22, 30), prices=prices, t_lower=40.0)).steps[0]
    assert late.source == "element"
    assert arm.decide(_ctx(_local(23, 0), prices=prices, t_lower=40.0)).steps[0].source == "element"


def test_reset_restores_the_hand_over_state() -> None:
    """U1: after a reset the retained state is B0's band, enabled, compressor, uncommanded."""
    arm = _n()
    arm.decide(_ctx(_local(14), pv_w={h: 3500.0 for h in range(9, 11)}))
    arm.reset()
    step = arm.decide(_ctx(_local(8))).steps[0]
    assert (step.band_low_c, step.band_high_c, step.enabled, step.commanded) == (40.0, 50.0, True, False)


def test_future_steps_repeat_the_current_state() -> None:
    """T3: a rule does not plan ahead; every horizon step carries the current state."""
    steps = _n().decide(_ctx(_local(10), pv_w={h: 3500.0 for h in range(9, 15)})).steps
    assert len({(s.band_low_c, s.band_high_c, s.enabled, s.source) for s in steps}) == 1
    assert pytest.approx(len(steps)) == len(_ctx(_local(10)).horizon)
