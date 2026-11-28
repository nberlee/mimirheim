"""Unit tests for scripts/dhw_benchmark/harness.py: harness configuration, battery and tariff."""

from __future__ import annotations

from datetime import UTC, date, datetime, timedelta
from pathlib import Path

import pytest
import yaml
from pydantic import ValidationError

from dhw_benchmark.harness import HarnessConfig, Periods, load_battery, load_harness, load_tariff

T0 = datetime(2026, 11, 2, 0, 0, tzinfo=UTC)
Q = timedelta(minutes=15)

MIMIRHEIM = {
    "mqtt": {"host": "localhost", "port": 1883, "client_id": "test"},
    "grid": {"import_limit_kw": 17.25, "export_limit_kw": 17.25},
    "batteries": {
        "home": {
            "capacity_kwh": 50.0,
            "min_soc_kwh": 10.0,
            "charge_segments": [{"power_max_kw": 8.6, "efficiency": 0.95}],
            "discharge_segments": [{"power_max_kw": 6.0, "efficiency": 0.9}, {"power_max_kw": 2.0, "efficiency": 0.8}],
            "wear_cost_eur_per_kwh": 0.04,
        }
    },
}


def test_the_battery_comes_from_the_mimirheim_configuration(tmp_path: Path) -> None:
    """Capacity and limits as configured; stacked segments sum with a power-weighted efficiency."""
    path = tmp_path / "mimirheim.yaml"
    path.write_text(yaml.safe_dump(MIMIRHEIM))
    battery = load_battery(path, "home")
    assert (battery.capacity_kwh, battery.min_soc_kwh, battery.charge_kw) == (50.0, 10.0, 8.6)
    assert battery.discharge_kw == pytest.approx(8.0)
    # An hour at full discharge: 8 kWh AC out for 6/0.9 + 2/0.8 kWh stored (mimirheim's SOC equation).
    assert 8.0 / battery.discharge_efficiency == pytest.approx(6.0 / 0.9 + 2.0 / 0.8)
    assert battery.round_trip_efficiency == pytest.approx(0.95 * battery.discharge_efficiency)
    with pytest.raises(KeyError):
        load_battery(path, "other")


def _price_config(tmp_path: Path, interval: str) -> Path:
    path = tmp_path / "nordpool.yaml"
    path.write_text(yaml.safe_dump({"nordpool": {
        "area": "NL",
        "import_formula": "(price + 0.09161) * 1.21 + 0.01989",
        "export_formula": "(price + 0.09161) * 1.21 + 0.01989 - 0.01199",
        "price_interval": interval,
    }}))
    return path


def test_retail_prices_follow_the_helper_formulas_and_hourly_billing(tmp_path: Path) -> None:
    """With hourly billing the hour's mean spot price applies to its four quarters."""
    tariff = load_tariff(_price_config(tmp_path, "hourly"), "price - 0.01199")
    spot = [(T0 + i * Q, p) for i, p in enumerate([0.10, 0.12, 0.14, 0.16, 0.20, 0.20, 0.20, 0.20])]
    prices = tariff.retail(spot, scenario="current")
    hour_mean = 0.13
    expected_import = (hour_mean + 0.09161) * 1.21 + 0.01989
    assert prices[T0][0] == pytest.approx(expected_import)
    assert prices[T0 + 3 * Q][0] == pytest.approx(expected_import)
    assert prices[T0][1] == pytest.approx(expected_import - 0.01199)
    assert prices[T0 + 4 * Q][0] == pytest.approx((0.20 + 0.09161) * 1.21 + 0.01989)


def test_the_2027_tariff_is_the_default_scenario(tmp_path: Path) -> None:
    """Spec §22: without a scenario, export uses the post-2027 formula even in 2026."""
    tariff = load_tariff(_price_config(tmp_path, "quarter_hourly"), "price - 0.01199")
    prices = tariff.retail([(T0, 0.10)])
    assert prices[T0][1] == pytest.approx(0.10 - 0.01199)
    assert prices[T0][0] == pytest.approx((0.10 + 0.09161) * 1.21 + 0.01989)


def test_quarter_hourly_billing_and_the_2027_export_switch(tmp_path: Path) -> None:
    """Current tariff: quarter-hourly billing; export switches formula at 2027-01-01."""
    tariff = load_tariff(_price_config(tmp_path, "quarter_hourly"), "price - 0.01199")
    late = datetime(2026, 12, 31, 22, 45, tzinfo=UTC)  # 23:45 local; 2027 starts at local midnight
    prices = tariff.retail([(T0, 0.10), (T0 + Q, 0.20), (late, 0.10), (late + Q, 0.10)], scenario="current")
    assert prices[T0 + Q][0] == pytest.approx((0.20 + 0.09161) * 1.21 + 0.01989)
    assert prices[late][1] == pytest.approx((0.10 + 0.09161) * 1.21 + 0.01989 - 0.01199)
    assert prices[late + Q][1] == pytest.approx(0.10 - 0.01199)


def test_the_harness_config_resolves_paths_and_validates(tmp_path: Path) -> None:
    """Relative paths resolve against the config's directory; bad periods and bands are rejected."""
    raw = {
        "data_dir": "data", "calibration": "calibration.json", "mimirheim_config": "~/m.yaml", "battery": "home",
        "price_config": "/abs/nordpool.yaml", "pv_config": "pv.yaml", "cache_dir": "cache",
        "periods": {"calibration_start": "2026-10-16", "calibration_end": "2026-10-29", "warmup_end": "2026-11-01"},
    }
    path = tmp_path / "harness.yaml"
    path.write_text(yaml.safe_dump(raw))
    config = load_harness(path)
    assert config.data_dir == (tmp_path / "data").resolve()
    assert config.mimirheim_config == Path("~/m.yaml").expanduser()
    assert config.price_config == Path("/abs/nordpool.yaml")
    assert config.min_run_minutes is None and config.min_off_minutes == 5
    with pytest.raises(ValidationError):
        Periods(calibration_start=date(2026, 10, 29), calibration_end=date(2026, 10, 16), warmup_end=date(2026, 11, 1))
    with pytest.raises(ValidationError):
        HarnessConfig.model_validate({**raw, "fallback_band_c": [46.0, 36.0]})
    with pytest.raises(ValidationError):
        HarnessConfig.model_validate({**raw, "unknown": 1})


def test_a_battery_with_efficiency_curves_is_rejected_explicitly(tmp_path: Path) -> None:
    """Curves are valid in mimirheim but not supported by the harness: a clear error, no crash."""
    curve = {k: v for k, v in MIMIRHEIM["batteries"]["home"].items() if not k.endswith("segments")}
    curve["charge_efficiency_curve"] = [{"power_kw": 0.0, "efficiency": 0.95}, {"power_kw": 8.6, "efficiency": 0.95}]
    curve["discharge_efficiency_curve"] = [{"power_kw": 0.0, "efficiency": 0.95}, {"power_kw": 8.6, "efficiency": 0.95}]
    path = tmp_path / "mimirheim.yaml"
    path.write_text(yaml.safe_dump({**MIMIRHEIM, "batteries": {"home": curve}}))
    from mimirheim.config.schema import load_config

    assert load_config(str(path)).batteries["home"].charge_segments is None  # valid for mimirheim
    with pytest.raises(ValueError, match="charge and discharge segments only"):
        load_battery(path, "home")


def test_the_price_section_is_validated_by_the_helper_schema(tmp_path: Path) -> None:
    """A misspelled formula field or a broken formula is rejected, not defaulted."""
    for section in ({"area": "NL", "import_formlua": "price"}, {"area": "NL", "import_formula": "price +"}):
        path = tmp_path / "nordpool.yaml"
        path.write_text(yaml.safe_dump({"nordpool": section}))
        with pytest.raises(ValidationError):
            load_tariff(path, "price")
