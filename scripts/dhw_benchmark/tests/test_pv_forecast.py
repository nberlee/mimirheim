"""Unit tests for scripts/dhw_benchmark/pv_forecast.py: archived PV forecast, cache and fallback."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest
import yaml

from dhw_benchmark import pv_forecast
from dhw_benchmark.pv_forecast import fit_irradiance_model, merge_cache, pv_series

T0 = datetime(2026, 11, 2, 12, 0, tzinfo=UTC)
Q = timedelta(minutes=15)

PV_CONFIG = {
    "mqtt": {"host": "localhost", "port": 1883, "client_id": "t"},
    "trigger_topic": "t/trigger",
    "open_meteo": {"base_url": "https://example.invalid", "forecast_days": 2, "past_hours": 1.0},
    "site": {"latitude": 52.0, "longitude": 5.0},
    "arrays": {
        "east": {"planes": [{"declination": 25, "azimuth": -90, "peak_power_kwp": 1.0}]},
        "west": {"planes": [{"declination": 25, "azimuth": 90, "peak_power_kwp": 1.0}]},
    },
}


def test_the_archive_fetch_reuses_the_helper_with_enough_past_days(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Every array is fetched with the helper's own function; past_hours covers the requested days; arrays sum."""
    path = tmp_path / "pv.yaml"
    path.write_text(yaml.safe_dump(PV_CONFIG))
    seen = []

    async def fake_fetch(*, array: object, api: object) -> dict[datetime, float]:
        seen.append(api.past_hours)  # type: ignore[attr-defined]
        return {T0: 1.0, T0 + Q: 2.0} if len(seen) == 1 else {T0: 1.0, T0 + Q: 2.0, T0 + 2 * Q: 5.0}

    monkeypatch.setattr(pv_forecast, "fetch_array", fake_fetch)
    series = pv_forecast.fetch_archive(path, days=45)
    assert seen == [45 * 24.0, 45 * 24.0]
    assert series == {T0: 2.0, T0 + Q: 4.0}  # the quarter only one array returned is left out


def test_the_cache_never_overwrites_cached_quarters(tmp_path: Path) -> None:
    """Later fetches only add quarters that are not cached yet."""
    path = tmp_path / "pv_forecast.csv"
    merged = merge_cache(path, {T0: 1.0, T0 + Q: 2.0, T0 + 2 * Q: 7.0}, fetched_at=T0 + 2 * Q)
    assert merged == {T0: 1.0, T0 + Q: 2.0}  # the quarter at the fetch time is a live forecast
    merged = merge_cache(path, {T0 + Q: 9.0, T0 + 2 * Q: 3.0}, fetched_at=T0 + 3 * Q)
    assert merged == {T0: 1.0, T0 + Q: 2.0, T0 + 2 * Q: 3.0}


def test_the_irradiance_fallback_fills_quarters_outside_the_archive() -> None:
    """A slope through the origin of recorded PV on irradiance; cached quarters win, flagged by source."""
    actual = {T0 + i * Q: 0.004 * g for i, g in enumerate([100.0, 300.0, 500.0, 0.0])}
    gti = {T0 + i * Q: g for i, g in enumerate([100.0, 300.0, 500.0, 0.0, 250.0])}
    slope = fit_irradiance_model(actual, gti)
    assert slope == pytest.approx(0.004)
    series = pv_series({T0: 0.9}, gti, slope, [T0, T0 + 4 * Q, T0 + 5 * Q])
    assert series[T0] == (0.9, "archive")
    assert series[T0 + 4 * Q] == (pytest.approx(1.0), "irradiance")
    assert series[T0 + 5 * Q] == (0.0, "missing")


def test_an_unfitted_irradiance_model_is_unavailable_not_zero() -> None:
    """Without overlapping irradiance the fallback cannot be fitted: quarters stay missing."""
    assert fit_irradiance_model({T0: 1.0}, {T0 + Q: 300.0}) is None
    series = pv_series({}, {T0: 400.0}, None, [T0])
    assert series[T0] == (0.0, "missing")
