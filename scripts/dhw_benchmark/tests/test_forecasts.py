"""Unit tests for scripts/dhw_benchmark/forecasts.py: price visibility and the same-hour forecaster."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from zoneinfo import ZoneInfo

import pytest

from dhw_benchmark.forecasts import SameHourForecaster, price_horizon_end

AMS = ZoneInfo("Europe/Amsterdam")
Q = timedelta(minutes=15)


def _local(y: int, m: int, d: int, h: int, minute: int = 0) -> datetime:
    return datetime(y, m, d, h, minute, tzinfo=AMS).astimezone(UTC)


def test_tomorrow_is_visible_from_13_local() -> None:
    """Spec §2: before 13:00 local the horizon ends at the next local midnight, from 13:00 a day later."""
    assert price_horizon_end(_local(2026, 11, 2, 12, 45)) == _local(2026, 11, 3, 0)
    assert price_horizon_end(_local(2026, 11, 2, 13, 0)) == _local(2026, 11, 4, 0)


def test_the_price_horizon_handles_dst_days() -> None:
    """Local midnights across the autumn DST change (25-hour day)."""
    end = price_horizon_end(_local(2026, 10, 24, 14, 0))
    assert end == _local(2026, 10, 26, 0)
    assert (end - _local(2026, 10, 25, 0)) == timedelta(hours=25)


def test_the_forecast_is_the_mean_of_the_same_local_hour_and_day_type() -> None:
    """14-day lookback before 00:00 local of the solve day, weekday and weekend apart."""
    history = {}
    start = _local(2026, 10, 19, 0)  # Monday
    for q in range(14 * 96):
        ts = start + q * Q
        weekend = ts.astimezone(AMS).weekday() >= 5
        history[ts] = (2.0 if weekend else 1.0) + (0.5 if ts.astimezone(AMS).hour == 7 else 0.0)
    f = SameHourForecaster(history, lookback_days=14)
    monday_7 = _local(2026, 11, 2, 7, 15)
    saturday_7 = _local(2026, 11, 7, 7, 15)
    values = f.forecast(_local(2026, 11, 2, 6, 0), [monday_7, saturday_7, _local(2026, 11, 2, 9, 0)])
    assert values == [pytest.approx(1.5), pytest.approx(2.5), pytest.approx(1.0)]


def test_no_history_after_the_refit_time_is_used() -> None:
    """Values on the solve day itself (after 00:00 local) do not enter the forecast."""
    refit = _local(2026, 11, 2, 0)
    history = {refit - Q: 1.0, refit + Q: 100.0, refit - timedelta(days=7) + Q: 1.0}
    f = SameHourForecaster(history, lookback_days=14)
    assert f.forecast(_local(2026, 11, 2, 8), [_local(2026, 11, 2, 0, 15)]) == [pytest.approx(1.0)]


def test_sparse_bins_fall_back_to_pooled_hours_then_the_mean_then_zero() -> None:
    """R6: an empty weekend bin uses the same hour over all days; an empty hour the lookback mean;
    no history gives 0; fallbacks are counted."""
    history = {_local(2026, 10, 26, 8, 0): 3.0, _local(2026, 10, 27, 10, 0): 1.0}  # weekdays only
    f = SameHourForecaster(history, lookback_days=14)
    solve = _local(2026, 11, 2, 0)
    saturday_8 = _local(2026, 10, 31, 8, 0) + timedelta(days=7)
    values = f.forecast(solve, [saturday_8, _local(2026, 11, 2, 15, 0)])
    assert values == [pytest.approx(3.0), pytest.approx(2.0)]
    assert f.fallbacks == {"pooled_hour": 1, "mean": 1, "zero": 0}
    empty = SameHourForecaster({}, lookback_days=14)
    assert empty.forecast(solve, [solve]) == [0.0] and empty.fallbacks["zero"] == 1


def test_the_lookback_covers_whole_local_days_across_dst() -> None:
    """The window starts at local midnight 14 days back, even across the October DST change."""
    first_hour = _local(2026, 10, 19, 0, 0)  # Monday 00:00 local, 14 days before 2026-11-02
    f = SameHourForecaster({first_hour: 5.0}, lookback_days=14)
    assert f.forecast(_local(2026, 11, 2, 6), [_local(2026, 11, 2, 0, 0)]) == [pytest.approx(5.0)]
