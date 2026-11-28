"""Unit tests for scripts/dhw_benchmark/prepare.py and summary.py."""

from __future__ import annotations

import json
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest

from dhw_benchmark.inputs import ActualsRow, TankRow
from dhw_benchmark.loop import run_arm
from dhw_benchmark.prepare import other_electricity
from dhw_benchmark.summary import summarize, write_outputs
from dhw_benchmark.tests.test_loop import FixedBand, _inputs, _settings

T0 = datetime(2026, 11, 2, 0, 0, tzinfo=UTC)
M = timedelta(minutes=1)


def test_other_electricity_is_base_ev_and_replayed_heat_pump_power() -> None:
    """Plan R8: replayed space heating and legionella power, aux in other minutes."""
    actuals = {T0: ActualsRow(ts=T0, base_load_kw=0.4, pv_kw=1.0, ev_kw=2.0, outdoor_temp_c=None)}
    tank = {}
    for k in range(15):
        mode = "space_heating" if k < 5 else "dhw" if k < 10 else "idle"
        tank[T0 + k * M] = TankRow(ts=T0 + k * M, t_top_c=None, t_lower_c=None, hp_electric_kw=3.0 if mode != "idle" else 0.1,
                                   mode=mode, compressor_on=mode != "idle", element_kw=0.0, brine_in_c=None)
    other = other_electricity(actuals, tank, aux_kw=0.05)
    assert other[T0] == pytest.approx(0.4 + 2.0 + (5 * 3.0 + 10 * 0.05) / 15)
    missing = {k: (r.model_copy(update={"hp_electric_kw": None}) if k == T0 + 4 * M else r) for k, r in tank.items()}
    assert other_electricity(actuals, missing, aux_kw=0.05)[T0] == pytest.approx(other[T0])  # R7 fill: 3.0 held


def test_the_summary_counts_scored_quarters_and_net_metering_only_for_the_current_tariff(tmp_path: Path) -> None:
    """Warm-up quarters are excluded; the net-metering sensitivity belongs to the current tariff."""
    result = run_arm(FixedBand(), _inputs(), _settings())
    inputs = _inputs()
    main = summarize(result, "2027", inputs.scored_start, inputs.scored_end)
    assert main["scored_quarters"] == 96 and "net_metering_cost_eur" not in main
    assert set(main["forecaster_fallbacks"]) == {"draw", "other"}
    assert main["cost_eur"] == pytest.approx(sum(q.settlement.cost_eur for q in result.quarters if q.scored))
    assert main["cost_adjusted_eur"] == pytest.approx(main["cost_eur"] - main["terminal_eur"])
    current = write_outputs(tmp_path, result, "current", inputs.scored_start, inputs.scored_end)
    assert "net_metering_cost_eur" in current
    assert json.loads((tmp_path / "summary.json").read_text())["tariff_scenario"] == "current"
    assert len((tmp_path / "quarters.csv").read_text().splitlines()) == len(result.quarters) + 1
    header = (tmp_path / "quarters.csv").read_text().splitlines()[0].split(",")
    assert {"planned_temp_c", "planned_heat_kwh", "commanded", "solve_seconds"} <= set(header)
    solves = json.loads((tmp_path / "solves.json").read_text())
    assert len(solves) == len(result.solves) and solves[0]["solver"] == "rule"
    cov = main["coverage"]
    assert cov["window_quarters"] == 96 and cov["scored_quarters"] == 96 and cov["excluded_hours_gaps"] == 0.0



def test_bridged_coverage_counts_every_fill_once_per_quarter() -> None:
    """A held price or a forecast-filled draw also makes a quarter bridged; counted once."""
    inputs = _inputs()
    hole = inputs.scored_start + timedelta(hours=3)
    inputs.prices.pop(hole)
    inputs.draws[hole] = None
    result = run_arm(FixedBand(), inputs, _settings())
    cov = summarize(result, "2027", inputs.scored_start, inputs.scored_end)["coverage"]
    assert cov["bridged_quarters"] == 1
