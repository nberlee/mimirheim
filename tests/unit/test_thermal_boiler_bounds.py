"""Unit tests for the temperature bounds of a thermal boiler with heat sources.

Heating only happens while the step peak stays at or below each source's
effective ceiling ``min(max_temp_c, setpoint_c)``, so no tank trajectory
exceeds ``max(highest effective ceiling, start)``. Using that, not the
largest source rating, as the upper bound keeps the compressor's exact
product and the peak ceilings tight. See IMPLEMENTATION_DETAILS.md §8,
subsection "Thermal boiler heat sources".
"""

from __future__ import annotations

import math
from typing import Any

import pytest

from mimirheim.config.schema import MimirheimConfig, ThermalBoilerConfig
from mimirheim.core.bundle import SolveBundle, ThermalBoilerInputs
from mimirheim.core.context import ModelContext
from mimirheim.core.model_builder import build_and_solve
from mimirheim.core.solver_backend import CBCSolverBackend
from mimirheim.devices.thermal_boiler import ThermalBoilerDevice

_DT = 0.25
_TANK: dict[str, Any] = {
    "volume_liters": 380.0,
    "setpoint_c": 55.0,
    "min_temp_c": 40.0,
    "cooling_rate_k_per_hour": 0.77,
    "compressor": {
        "heat_output_kw": 7.2,
        "elec_kw_at_temp": [{"temp_c": 35.0, "elec_kw": 1.07}, {"temp_c": 58.0, "elec_kw": 2.08}],
        "max_temp_c": 58.0,
    },
    "element": {"power_kw": 6.2, "max_temp_c": 65.0},
}


def _device(t0: float, horizon: int = 4) -> tuple[ModelContext, ThermalBoilerDevice]:
    ctx = ModelContext(solver=CBCSolverBackend(), horizon=horizon, dt=_DT)
    device = ThermalBoilerDevice(name="dhw", config=ThermalBoilerConfig.model_validate(_TANK))
    device.add_variables(ctx)
    device.add_constraints(ctx, inputs=ThermalBoilerInputs(current_temp_c=t0))
    return ctx, device


def test_the_upper_bound_is_the_effective_heating_ceiling() -> None:
    """Sources rated 58 and 65 C under a 55 C setpoint bound the tank at 55 C, not 65 C."""
    _, device = _device(45.0)
    assert device._upper_c == 55.0


def test_a_tank_starting_above_the_ceiling_cools_passively() -> None:
    ctx, device = _device(60.0)
    assert device._upper_c == 60.0
    ctx.solver.set_objective_minimize(device._T_tank[3])
    assert ctx.solver.solve() == "optimal"
    assert ctx.solver.var_value(device._T_tank[3]) == pytest.approx(60.0 - 4 * 0.77 * _DT)


def test_a_long_compressor_and_element_horizon_is_proven_optimal_quickly() -> None:
    """With the effective ceiling as bound, 92 steps solve to optimality well within 20 s.

    With the largest source rating (65 C) as bound the same case stays
    unproven at the time limit.
    """
    n = 92
    config = MimirheimConfig.model_validate({
        "mqtt": {"host": "localhost", "client_id": "t"},
        "grid": {"import_limit_kw": 17.0, "export_limit_kw": 17.0},
        "static_loads": {"base_load": {}},
        "thermal_boilers": {"dhw": _TANK},
        "solver": {"time_limit_seconds": 20.0, "threads": 1},
    })
    prices = [0.20 + 0.15 * math.sin(i / 8) for i in range(n)]
    bundle = SolveBundle.model_validate({
        "solve_time_utc": "2026-11-02T00:00:00Z",
        "horizon_prices": prices,
        "horizon_export_prices": [p - 0.1 for p in prices],
        "horizon_confidence": [1.0] * n,
        "pv_forecast": [0.0] * n,
        "base_load_forecast": [0.3] * n,
        "thermal_boiler_inputs": {"dhw": {"current_temp_c": 44.0}},
    })
    result = build_and_solve(bundle, config)
    assert result.solve_status == "optimal"
