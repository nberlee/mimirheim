"""Unit tests for scripts/dhw_benchmark/household.py and scoring.py: balance, battery, cost, terminal value."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta

import pytest

from dhw_benchmark.harness import Battery
from dhw_benchmark.household import balance, run_battery
from dhw_benchmark.scoring import QuarterSettlement, net_metering_cost, quarter_cost, terminal_value

BATTERY = Battery(capacity_kwh=50.0, min_soc_kwh=10.0, charge_kw=8.6, discharge_kw=8.6, charge_efficiency=0.95,
                  discharge_efficiency=0.9, wear_eur_per_kwh=0.04)
T0 = datetime(2026, 11, 2, 0, 0, tzinfo=UTC)
Q = timedelta(minutes=15)


def test_the_battery_follows_its_setpoint_with_efficiency() -> None:
    """Charging stores AC times the charge efficiency; discharging takes AC over the discharge efficiency."""
    step = run_battery(BATTERY, 30.0, 4.0)
    assert (step.charge_kw, step.discharge_kw, step.limited) == (4.0, 0.0, False)
    assert step.soc_kwh == pytest.approx(30.0 + 4.0 * 0.25 * 0.95)
    step = run_battery(BATTERY, 30.0, -3.0)
    assert step.discharge_kw == 3.0 and step.soc_kwh == pytest.approx(30.0 - 3.0 * 0.25 / 0.9)


def test_the_battery_respects_power_and_soc_limits() -> None:
    """A setpoint above the power limit or past a SOC limit is cut and flagged."""
    assert run_battery(BATTERY, 30.0, 12.0).charge_kw == 8.6
    full = run_battery(BATTERY, 49.9, 8.0)
    assert full.limited and full.soc_kwh == pytest.approx(50.0)
    assert full.charge_kw == pytest.approx(0.1 / (0.95 * 0.25))
    empty = run_battery(BATTERY, 10.2, -8.0)
    assert empty.limited and empty.soc_kwh == pytest.approx(10.0)
    assert empty.discharge_kw == pytest.approx(0.2 * 0.9 / 0.25)


def test_the_household_balance_closes() -> None:
    """Net load = base + EV - PV + heat pump + charge - discharge; split into import and export."""
    b = balance(base_kw=0.4, ev_kw=0.0, pv_kw=3.0, hp_kw=1.5, charge_kw=0.0, discharge_kw=0.0)
    assert (b.import_kw, b.export_kw) == (0.0, pytest.approx(1.1))
    b = balance(base_kw=0.4, ev_kw=7.0, pv_kw=1.0, hp_kw=0.1, charge_kw=2.0, discharge_kw=0.0)
    assert b.import_kw == pytest.approx(8.5) and b.export_kw == 0.0


def test_quarter_cost_is_energy_times_retail_price() -> None:
    """Marginal energy-cost proxy: import at the import price minus export at the export price."""
    cost = quarter_cost(T0, 2.0, 0.4, import_price=0.25, export_price=0.08)
    assert (cost.import_kwh, cost.export_kwh) == (0.5, 0.1)
    assert cost.cost_eur == pytest.approx(0.5 * 0.25 - 0.1 * 0.08)


def test_net_metering_values_a_proportional_share_of_export_at_the_mean_import_price() -> None:
    """Spec §14.5: before 2027 a share min(1, import/export) of each export is valued at the
    period-mean import price, the rest at its own export price; 2027 quarters are excluded."""
    quarters = [
        QuarterSettlement(T0, 1.0, 0.0, 0.30, 0.10),
        QuarterSettlement(T0 + Q, 0.0, 2.0, 0.20, 0.05),
        QuarterSettlement(datetime(2027, 1, 2, tzinfo=UTC), 0.0, 1.0, 0.25, 0.04),
    ]
    share = 1.0 / 2.0
    mean_import = (0.30 + 0.20) / 2
    expected_before = 1.0 * 0.30 - (2.0 * share * mean_import + 2.0 * (1 - share) * 0.05)
    expected_after = -1.0 * 0.04
    assert net_metering_cost(quarters) == pytest.approx(expected_before + expected_after)


def test_terminal_value_counts_tank_heat_above_comfort_and_usable_battery_energy() -> None:
    """Spec §12.6: tank heat above 40 C at the mean import price over the reference COP;
    battery energy above its minimum at the mean import price times the round-trip efficiency."""
    from dhw_benchmark.plant import KWH_PER_LITRE_KELVIN

    value = terminal_value([38.0, 42.0, 45.0, 50.0], [90.0, 90.0, 100.0, 100.0], 30.0, BATTERY, 0.25, 3.0)
    heat = KWH_PER_LITRE_KELVIN * (90.0 * 2.0 + 100.0 * 5.0 + 100.0 * 10.0)
    assert value.tank_heat_kwh == pytest.approx(heat)
    assert value.tank_eur == pytest.approx(heat * 0.25 / 3.0)
    assert value.battery_eur == pytest.approx(20.0 * 0.25 * 0.95 * 0.9)
