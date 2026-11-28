"""Unit tests for scripts/dhw_benchmark/appliance.py: the 1-minute appliance model."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta

import pytest

from dhw_benchmark.appliance import Appliance, ApplianceState, MinuteInput, StepCommand
from dhw_benchmark.calib_fit import FitSettings, FourNodeParams
from dhw_benchmark.compressor import PowerModel
from dhw_benchmark.inputs import TankRow
from dhw_benchmark.model import CalibratedModel
from dhw_benchmark.plant import PlantState

T0 = datetime(2026, 11, 2, 0, 0, tzinfo=UTC)
M = timedelta(minutes=1)
PARAMS = FourNodeParams(0.5, 0.6, 1.2, 0.01, 0.02, 0.0024, 0.0026, 4.2, 0.08, -0.12)
MODEL = CalibratedModel(params=PARAMS, settings=FitSettings(18.0, 12.0, 0.05, "A", 0), domain=None)
POWER = PowerModel("first", (1.4, 0.02, 0.03), {"t_first": (10.0, 70.0), "source": (0.0, 20.0)}, (0.5, 2.5))
BAND = StepCommand(band_low_c=40.0, band_high_c=46.0, source="compressor", fallback=False)


def _appliance(min_run: int | None = None) -> Appliance:
    return Appliance(MODEL, POWER, element_kw=6.2, min_off_minutes=5, min_run_minutes=min_run, stop_rule="tank_a_mean",
                     comfort_c=40.0)


def _state(temps: list[float], off: int = 60) -> ApplianceState:
    return ApplianceState(plant=PlantState(temps_c=temps), running=False, run_minutes=0, off_minutes=off)


def _minute(i: int, mode: str | None = "idle", hp: float | None = 0.05, draw: float = 0.0, **kw: object) -> MinuteInput:
    row = TankRow(ts=T0 + i * M, t_top_c=None, t_lower_c=None, hp_electric_kw=hp, mode=mode,
                  compressor_on=kw.pop("compressor_on", mode in ("space_heating", "legionella")),
                  element_kw=kw.pop("element_kw", 0.0), brine_in_c=kw.pop("brine_in_c", None))
    replay = hp if mode in ("space_heating", "legionella") else None
    return MinuteInput(row=row, source_c=10.0, draw_kwh=draw, replay_kw=kw.pop("replay_kw", replay))


def _quarter(start: int = 0, **kw: object) -> list[MinuteInput]:
    return [_minute(start + i, **kw) for i in range(15)]


def test_the_thermostat_starts_below_the_low_target_and_stops_at_the_high_target() -> None:
    """Start when the tank A mean is below band_low; heat until the stop rule reaches band_high."""
    app = _appliance()
    state = _state([30.0, 34.0, 44.0, 50.0])
    total_starts, run = 0, 0
    for q in range(8):
        state, totals = app.run_quarter(state, BAND, _quarter(15 * q))
        total_starts += totals.starts
        run += totals.run_minutes
    assert total_starts == 1 and 0 < run < 120 and not state.running
    a_mean = 0.5 * state.plant.temps_c[0] + 0.5 * state.plant.temps_c[1]
    assert a_mean >= 46.0 - 1.0


def test_no_start_above_the_low_target_and_the_minimum_off_time_holds() -> None:
    """A warm tank does not start; a cold tank waits for the minimum off time."""
    app = _appliance()
    _, warm = app.run_quarter(_state([42.0, 44.0, 46.0, 50.0]), BAND, _quarter())
    assert warm.starts == 0 and warm.compressor_kwh == 0.0
    state, cold = app.run_quarter(_state([30.0, 34.0, 44.0, 50.0], off=2), BAND, _quarter())
    assert cold.starts == 1 and cold.run_minutes == 12  # waits 3 minutes first


def test_electricity_is_aux_plus_compressor_plus_element_and_replay_is_exclusive() -> None:
    """R1: outside space heating and legionella, aux + simulated compressor; the recorded
    dhw electricity is not used."""
    app = _appliance()
    recorded_dhw = _quarter(mode="dhw", hp=1.9, compressor_on=True, brine_in_c=10.0)
    state, totals = app.run_quarter(_state([30.0, 34.0, 44.0, 50.0]), BAND, recorded_dhw)
    assert totals.aux_kwh == pytest.approx(0.05 * 15 / 60)
    assert totals.replay_kwh == 0.0
    assert totals.hp_kwh == pytest.approx(totals.aux_kwh + totals.compressor_kwh + totals.element_kwh)
    assert 0.0 < totals.compressor_kwh <= 2.5 * 15 / 60


def test_space_heating_has_priority_and_interrupts_a_run() -> None:
    """Spec §12.4: no dhw in a recorded space-heating minute; a running dhw run is interrupted,
    a violation only when a configured minimum run is cut; the recorded electricity is replayed."""
    app = _appliance(min_run=20)
    state, first = app.run_quarter(_state([30.0, 34.0, 44.0, 50.0]), BAND, _quarter())
    assert state.running and first.starts == 1
    state, second = app.run_quarter(state, BAND, _quarter(15, mode="space_heating", hp=2.4))
    assert not state.running and second.interruptions == 1 and second.arbitration_violations == 1
    assert second.replay_kwh == pytest.approx(2.4 * 15 / 60) and second.compressor_kwh == 0.0


def test_legionella_is_replayed_whatever_the_command() -> None:
    """Recorded legionella: recorded electricity, recorded heat input on the simulated state,
    identical for any command."""
    leg = _quarter(mode="legionella", hp=7.8, element_kw=6.2, compressor_on=True, brine_in_c=10.0)
    results = []
    for command in (BAND, StepCommand(30.0, 35.0, "compressor", False), StepCommand(40.0, 60.0, "element", False)):
        state, totals = _appliance().run_quarter(_state([40.0, 44.0, 46.0, 50.0]), command, leg)
        results.append((round(totals.hp_kwh, 9), [round(t, 9) for t in state.plant.temps_c]))
    assert results[0] == results[1] == results[2]
    assert results[0][0] == pytest.approx(7.8 * 15 / 60)


def test_an_element_step_is_electric_only_and_stops_at_its_target() -> None:
    """R2: the compressor is off; the element heats A_high until it reaches band_high."""
    app = _appliance()
    element = StepCommand(band_low_c=40.0, band_high_c=50.0, source="element", fallback=False)
    state, totals = app.run_quarter(_state([30.0, 46.0, 44.0, 50.0]), element, _quarter())
    assert totals.compressor_kwh == 0.0 and totals.starts == 0
    assert 0.0 < totals.element_kwh < 6.2 * 15 / 60
    assert state.plant.temps_c[1] == pytest.approx(50.0, abs=1.5)


def test_an_element_step_still_heats_during_space_heating() -> None:
    """S1: the element adds its electricity to the replayed space heating."""
    element = StepCommand(band_low_c=40.0, band_high_c=60.0, source="element", fallback=False)
    _, totals = _appliance().run_quarter(_state([30.0, 40.0, 44.0, 50.0]), element, _quarter(mode="space_heating", hp=2.0))
    assert totals.element_kwh == pytest.approx(6.2 * 15 / 60)
    assert totals.hp_kwh == pytest.approx(2.0 * 15 / 60 + 6.2 * 15 / 60)


def test_draws_below_comfort_are_counted_as_unmet() -> None:
    """A lukewarm outlet delivers less than requested; unmet heat and minutes are counted."""
    app = _appliance()
    _, warm = app.run_quarter(_state([40.0, 44.0, 46.0, 50.0]), BAND, _quarter(draw=0.05))
    assert warm.unmet_kwh == 0.0 and warm.requested_kwh == pytest.approx(0.75)
    _, cold = app.run_quarter(_state([20.0, 25.0, 30.0, 35.0]), StepCommand(10.0, 20.0, "compressor", False),
                              _quarter(draw=0.05))
    assert cold.unmet_kwh > 0.0 and cold.unmet_minutes == 15


def test_a_start_under_a_fallback_command_is_a_backstop_start() -> None:
    """Spec §13.2: a thermostat start while the step is the fallback band."""
    fallback = StepCommand(40.0, 46.0, "compressor", fallback=True)
    _, totals = _appliance().run_quarter(_state([30.0, 34.0, 44.0, 50.0]), fallback, _quarter())
    assert totals.starts == 1 and totals.backstop_starts == 1


def test_a_replayed_minute_without_resolved_power_is_counted() -> None:
    """R7: the caller resolves replay power; an unresolved minute uses 0 and is counted."""
    minutes = _quarter(mode="space_heating", hp=None, replay_kw=None)
    _, totals = _appliance().run_quarter(_state([42.0, 44.0, 46.0, 50.0]), BAND, minutes)
    assert totals.replay_missing_minutes == 15 and totals.replay_kwh == 0.0
    filled = _quarter(mode="space_heating", hp=None, replay_kw=2.4)
    _, totals = _appliance().run_quarter(_state([42.0, 44.0, 46.0, 50.0]), BAND, filled)
    assert totals.replay_kwh == pytest.approx(2.4 * 15 / 60) and totals.replay_missing_minutes == 0


def test_an_element_step_waits_for_an_owed_minimum_compressor_run() -> None:
    """Spec §5: a running compressor completes a configured minimum run before the element."""
    app2 = _appliance(min_run=20)
    state2, _ = app2.run_quarter(_state([30.0, 34.0, 44.0, 50.0]), BAND, _quarter()[:2])
    element = StepCommand(40.0, 60.0, "element", False)
    state2, totals = app2.run_quarter(state2, element, _quarter(2))
    assert totals.compressor_kwh > 0.0 and totals.run_minutes == 15  # still owed: 2 + 15 < 20
    assert totals.element_kwh == 0.0


def test_a_start_resets_the_off_time() -> None:
    """The off-time counter restarts when a run starts."""
    state, _ = _appliance().run_quarter(_state([30.0, 34.0, 44.0, 50.0], off=60), BAND, _quarter())
    assert state.running and state.off_minutes == 0


def test_legionella_replay_keeps_the_clamp_diagnostics() -> None:
    """AG, AL: a legionella compressor minute outside the calibrated domain is counted."""
    from dhw_benchmark.calib_heat import CopDomain

    narrow = CalibratedModel(params=PARAMS, settings=MODEL.settings, domain=CopDomain(8.0, 9.0, 30.0, 35.0))
    app = Appliance(narrow, POWER, 6.2, 5, None, "tank_a_mean", 40.0)
    leg = _quarter(mode="legionella", hp=1.9, compressor_on=True, brine_in_c=12.0)
    _, totals = app.run_quarter(_state([50.0, 52.0, 54.0, 55.0]), BAND, leg)
    assert totals.domain_clamp_minutes == 15


def test_an_unsupported_comfort_temperature_is_rejected() -> None:
    """The draw accounting uses the plant's 40 C; another value is refused, not ignored."""
    with pytest.raises(ValueError):
        Appliance(MODEL, POWER, 6.2, 5, None, "tank_a_mean", 45.0)


def test_a_disabled_step_starts_nothing_and_stops_a_run_unless_a_minimum_is_owed() -> None:
    """T4: neither source starts; a running compressor stops, or completes an owed minimum run."""
    off = StepCommand(40.0, 46.0, "compressor", False, enabled=False)
    _, cold = _appliance().run_quarter(_state([20.0, 25.0, 30.0, 35.0]), off, _quarter())
    assert cold.starts == 0 and cold.compressor_kwh == 0.0
    running, _ = _appliance().run_quarter(_state([30.0, 34.0, 44.0, 48.0]), BAND, _quarter()[:3])
    assert running.running
    stopped, totals = _appliance().run_quarter(running, off, _quarter(3))
    assert not stopped.running and totals.run_minutes == 0
    owed_app = _appliance(min_run=10)
    running, _ = owed_app.run_quarter(_state([30.0, 34.0, 44.0, 48.0]), BAND, _quarter()[:3])
    _, totals = owed_app.run_quarter(running, off, _quarter(3))
    assert totals.run_minutes == 7  # 3 + 7 = the owed 10 minutes
    element_off = StepCommand(40.0, 60.0, "element", False, enabled=False)
    _, totals = _appliance().run_quarter(_state([30.0, 40.0, 44.0, 50.0]), element_off, _quarter())
    assert totals.element_kwh == 0.0


def test_start_events_record_their_minute() -> None:
    """T10: compressor and element starts carry the minute index within the quarter."""
    _, totals = _appliance().run_quarter(_state([30.0, 34.0, 44.0, 50.0], off=2), BAND, _quarter())
    assert totals.start_minutes == [3]
    element = StepCommand(40.0, 60.0, "element", False)
    _, totals = _appliance().run_quarter(_state([30.0, 40.0, 44.0, 50.0]), element, _quarter())
    assert totals.element_start_minutes == [0]


def test_the_start_uses_the_probe_mean_not_the_tank_a_mean() -> None:
    """Spec §24: [30, 34, 44, 52] has probe mean 41 (no start below 40) but tank A mean 32."""
    _, totals = _appliance().run_quarter(_state([30.0, 34.0, 44.0, 52.0]), BAND, _quarter()[:1])
    assert totals.starts == 0
    alt_settings = FitSettings(18.0, 12.0, 0.05, "A", 1)  # lower probe in A_high
    alt = Appliance(CalibratedModel(params=PARAMS, settings=alt_settings, domain=None), POWER, 6.2, 5, None,
                    "probe_mean", 40.0)
    _, totals = alt.run_quarter(_state([20.0, 30.0, 44.0, 52.0]), BAND, _quarter()[:1])  # (30 + 52) / 2 = 41
    assert totals.starts == 0
    _, totals = alt.run_quarter(_state([20.0, 26.0, 44.0, 52.0]), BAND, _quarter()[:1])  # (26 + 52) / 2 = 39
    assert totals.starts == 1


def test_the_probe_mean_stop_rule_ends_a_run_at_the_high_target() -> None:
    """Spec §24: a running compressor at [42, 44, 46, 50] stops at high 46 (probe mean 46, tank A mean 43)."""
    app = Appliance(MODEL, POWER, 6.2, 5, None, "probe_mean", 40.0)
    running = ApplianceState(plant=PlantState(temps_c=[42.0, 44.0, 46.0, 50.0]), running=True, run_minutes=10,
                             off_minutes=0)
    state, totals = app.run_quarter(running, BAND, _quarter()[:1])
    assert not state.running and totals.run_minutes == 0
    old = Appliance(MODEL, POWER, 6.2, 5, None, "tank_a_mean", 40.0)
    state, totals = old.run_quarter(running, BAND, _quarter()[:1])
    assert state.running
