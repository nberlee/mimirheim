"""Unit tests for heat sources combined with standby loss (integration of the two thermal boiler modes).

The heat mode (legacy heater, or a compressor and/or element) and the loss
mode (cooling rate, or standby loss with an optional draw forecast) are
independent. These tests cover the combination: one tank equation, the soft
floor, the bounds the compressor's exact product needs, the run carry-over
and the validation rules. See IMPLEMENTATION_DETAILS.md §8, subsection "Heat
sources with standby loss".
"""

from __future__ import annotations

from typing import Any

import pytest
from pydantic import ValidationError

from mimirheim.config.schema import ThermalBoilerConfig
from mimirheim.core.bundle import ThermalBoilerInputs
from mimirheim.core.context import ModelContext
from mimirheim.core.solver_backend import CBCSolverBackend
from mimirheim.devices.thermal_boiler import ThermalBoilerDevice, _WATER_THERMAL_CAP_KWH_PER_LITRE_K

_DT = 0.25
_VOLUME = 200.0
_CAP = _VOLUME * _WATER_THERMAL_CAP_KWH_PER_LITRE_K
_LOSS = 0.002
_AMBIENT = 18.0
_COMPRESSOR = {
    "heat_output_kw": 4.5,
    "elec_kw_at_temp": [{"temp_c": 35.0, "elec_kw": 1.1}, {"temp_c": 58.0, "elec_kw": 1.9}],
    "max_temp_c": 55.0,
}


def _config(compressor: bool = True, element: bool = False, draw: bool = True, **overrides: Any) -> ThermalBoilerConfig:
    data: dict[str, Any] = {
        "volume_liters": _VOLUME,
        "setpoint_c": 55.0,
        "min_temp_c": 40.0,
        "standby_loss_kw_per_k": _LOSS,
        "ambient_temp_c": _AMBIENT,
        "use_draw_forecast": draw,
    }
    if compressor:
        data["compressor"] = dict(_COMPRESSOR)
    if element:
        data["element"] = {"power_kw": 6.2, "max_temp_c": 67.0}
    data.update(overrides)
    return ThermalBoilerConfig.model_validate(data)


def _build(cfg: ThermalBoilerConfig, draw_kw: list[float] | None, t0: float = 45.0,
           run_minutes: float | None = None) -> tuple[ModelContext, ThermalBoilerDevice]:
    horizon = len(draw_kw) if draw_kw is not None else 4
    ctx = ModelContext(solver=CBCSolverBackend(), horizon=horizon, dt=_DT)
    device = ThermalBoilerDevice(name="dhw", config=cfg)
    device.add_variables(ctx)
    device.add_constraints(
        ctx, inputs=ThermalBoilerInputs(current_temp_c=t0, draw_kw=draw_kw, current_run_minutes=run_minutes)
    )
    return ctx, device


def _next(prior: float, heat_kw: float, draw: float) -> float:
    return prior + (heat_kw - _LOSS * (prior - _AMBIENT) - draw) * _DT / _CAP


def test_compressor_tank_follows_the_standby_equation_with_draws() -> None:
    """D1: T[t] = T[t-1] + heat - (L (T[t-1] - room) + draw) dt / cap, for a compressor tank."""
    draws = [0.0, 1.0, 0.0, 2.0]
    pattern = [1, 0, 0, 1]
    ctx, device = _build(_config(), draws)
    for t, on in enumerate(pattern):
        ctx.solver.add_constraint(device._heater_on[t] == on)
    ctx.solver.set_objective_minimize(device.floor_shortfall_kh(ctx))
    assert ctx.solver.solve() in ("optimal", "feasible")
    prior = 45.0
    for t in ctx.T:
        prior = _next(prior, 4.5 * pattern[t], draws[t])
        assert ctx.solver.var_value(device._T_tank[t]) == pytest.approx(prior, abs=1e-6)


def test_the_floor_is_soft_for_a_source_tank_with_standby_loss() -> None:
    """D2: a draw the compressor cannot cover dips below the floor and is measured as shortfall."""
    draws = [12.0, 0.0, 0.0, 0.0]
    ctx, device = _build(_config(), draws)
    ctx.solver.set_objective_minimize(device.floor_shortfall_kh(ctx))
    assert ctx.solver.solve() in ("optimal", "feasible")
    assert ctx.solver.var_value(device._shortfall[0]) > 0.0


def test_an_element_only_standby_tank_has_no_lower_bound() -> None:
    """D3': an extreme draw takes an element-only tank far below the floor without infeasibility."""
    ctx, device = _build(_config(compressor=False, element=True), [50.0, 0.0, 0.0, 0.0])
    ctx.solver.set_objective_minimize(device.floor_shortfall_kh(ctx))
    assert ctx.solver.solve() in ("optimal", "feasible")
    assert ctx.solver.var_value(device._T_tank[0]) < 0.0


def test_a_compressor_standby_tank_stops_5_k_below_the_floor() -> None:
    """D3' (explicit contract change): beyond min_temp_c - 5 despite full heating, the solve is infeasible."""
    ctx, device = _build(_config(), [50.0, 0.0, 0.0, 0.0])
    ctx.solver.set_objective_minimize(device.floor_shortfall_kh(ctx))
    assert ctx.solver.solve() == "infeasible"


def test_a_cold_start_is_planned_from_5_k_below_the_floor_with_positive_power() -> None:
    """A compressor standby tank measured at 10 C starts at min_temp_c - 5 in the model.

    A steep power curve that turns negative below 35 C must not make a
    running compressor count as generation.
    """
    steep = {**_COMPRESSOR, "elec_kw_at_temp": [{"temp_c": 35.0, "elec_kw": 0.5}, {"temp_c": 58.0, "elec_kw": 3.0}]}
    cfg = _config(draw=False, ambient_temp_c=35.0, standby_loss_kw_per_k=0.05, compressor=steep)
    ctx, device = _build(cfg, None, t0=10.0)
    for t in ctx.T:
        ctx.solver.add_constraint(device._heater_on[t] == 1)
    ctx.solver.set_objective_minimize(device.floor_shortfall_kh(ctx))
    assert ctx.solver.solve() in ("optimal", "feasible")
    first = 35.0 + 4.5 * _DT / _CAP - 0.05 * (35.0 - 35.0) * _DT / _CAP
    assert ctx.solver.var_value(device._T_tank[0]) == pytest.approx(first, abs=1e-6)
    for t in ctx.T:
        assert ctx.solver.var_value(device._comp_kw[t]) > 0.0


def test_an_element_only_tank_in_a_warmer_room_stays_feasible() -> None:
    """An element-only standby tank at 60 C in an 80 C room warms passively past its ceiling without infeasibility."""
    loss = 0.5
    cfg = _config(compressor=False, element=True, draw=False, ambient_temp_c=80.0, standby_loss_kw_per_k=loss)
    ctx, device = _build(cfg, None, t0=60.0)
    ctx.solver.set_objective_minimize(device.floor_shortfall_kh(ctx))
    assert ctx.solver.solve() in ("optimal", "feasible")
    a, temp = loss * _DT / _CAP, 60.0
    for t in ctx.T:
        temp = temp + a * (80.0 - temp)
        assert ctx.solver.var_value(device._T_tank[t]) == pytest.approx(temp, abs=1e-6)
    assert temp > 67.0


def test_the_run_carry_over_follows_the_standby_trajectory() -> None:
    """D4': standby mode with min_run_steps 4 and a 15-minute-old run forces the next steps without error."""
    cfg = _config(min_run_steps=4)
    ctx, device = _build(cfg, [0.0, 0.5, 0.0, 0.0], t0=35.0, run_minutes=15.0)
    ctx.solver.set_objective_minimize(device.floor_shortfall_kh(ctx))
    assert ctx.solver.solve() in ("optimal", "feasible")
    forced = [ctx.solver.var_value(device._heater_on[t]) for t in range(3)]
    assert forced == pytest.approx([1.0, 1.0, 1.0])
    expected, prior = [], 35.0
    for draw in [0.0, 0.5, 0.0]:
        prior = _next(prior, 4.5, draw)
        expected.append(prior)
    assert [ctx.solver.var_value(device._T_tank[t]) for t in range(3)] == pytest.approx(expected, abs=1e-6)


def test_the_room_must_be_5_k_below_the_floor_for_a_compressor_standby_tank() -> None:
    """Revision 4: a room above min_temp_c - 5 is rejected; exactly min_temp_c - 5 is accepted."""
    with pytest.raises(ValidationError, match="ambient_temp_c"):
        _config(ambient_temp_c=35.5)
    assert _config(ambient_temp_c=35.0).ambient_temp_c == 35.0
    assert _config(compressor=False, element=True, ambient_temp_c=38.0).ambient_temp_c == 38.0


def test_a_standby_loss_beyond_the_tank_capacity_per_step_is_rejected() -> None:
    """Revision 4: L * 0.25 h must not exceed the tank's heat capacity per kelvin."""
    with pytest.raises(ValidationError, match="standby loss"):
        _config(standby_loss_kw_per_k=_CAP / _DT * 1.01)
    assert _config(standby_loss_kw_per_k=_CAP / _DT * 0.99).standby_loss_kw_per_k is not None


def test_heat_and_loss_modes_combine_independently() -> None:
    """Every heat mode validates with every loss mode; a draw forecast needs standby loss."""
    assert _config(draw=False, standby_loss_kw_per_k=None, ambient_temp_c=None, cooling_rate_k_per_hour=1.0)
    assert ThermalBoilerConfig.model_validate({
        "volume_liters": 200.0, "setpoint_c": 55.0, "min_temp_c": 40.0, "elec_power_kw": 3.0,
        "standby_loss_kw_per_k": _LOSS, "ambient_temp_c": _AMBIENT,
    })
    with pytest.raises(ValidationError, match="use_draw_forecast"):
        _config(draw=True, standby_loss_kw_per_k=None, ambient_temp_c=None, cooling_rate_k_per_hour=1.0)


def test_standby_bounds_use_the_effective_heating_ceiling() -> None:
    """Sources rated above the setpoint bound the tank at the setpoint (effective ceiling), not their rating."""
    _, device = _build(_config(element=True), [0.0] * 4)  # compressor 55, element 67, setpoint 55
    assert device._upper_c == 55.0
    _, hot = _build(_config(element=True), [0.0] * 4, t0=58.0)
    assert hot._upper_c == 58.0
    cfg = _config(compressor=False, element=True, draw=False, ambient_temp_c=30.0, standby_loss_kw_per_k=0.05)
    _, element_only = _build(cfg, None)
    a, h = 0.05 * _DT / _CAP, 6.2 * _DT / _CAP
    assert element_only._upper_c == pytest.approx(55.0 + a * h)


def test_heating_into_a_room_at_the_ceiling_stays_feasible() -> None:
    """Plan revision 2: room at the ceiling C, start C - h, one full element step ends at C + a h, then coasts."""
    loss = 0.05
    a, h = loss * _DT / _CAP, 6.2 * _DT / _CAP
    cfg = _config(compressor=False, element=True, draw=False, ambient_temp_c=55.0, standby_loss_kw_per_k=loss)
    ctx, device = _build(cfg, None, t0=55.0 - h)
    ctx.solver.add_constraint(device._elem_kw[0] == 6.2)
    for t in (1, 2, 3):
        ctx.solver.add_constraint(device._elem_kw[t] == 0.0)
    ctx.solver.set_objective_minimize(device.floor_shortfall_kh(ctx))
    assert ctx.solver.solve() in ("optimal", "feasible")
    first = 55.0 + a * h
    assert ctx.solver.var_value(device._T_tank[0]) == pytest.approx(first, abs=1e-6)
    assert ctx.solver.var_value(device._T_tank[1]) == pytest.approx(first - a * (first - 55.0), abs=1e-6)
