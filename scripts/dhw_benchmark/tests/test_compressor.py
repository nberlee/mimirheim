"""Unit tests for scripts/dhw_benchmark/compressor.py: the compressor electric power model."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta

import pytest

from dhw_benchmark.calib_fit import FitSettings, FourNodeParams
from dhw_benchmark.compressor import PowerModel, build_power_model, fit_power, window_samples
from dhw_benchmark.draws import DrawTrace
from dhw_benchmark.inputs import TankRow
from dhw_benchmark.model import CalibratedModel

MONDAY = datetime(2026, 11, 2, 0, 0, tzinfo=UTC)
M = timedelta(minutes=1)
PARAMS = FourNodeParams(0.5, 0.6, 1.2, 0.01, 0.02, 0.0024, 0.0026, 4.2, 0.08, -0.12)
MODEL = CalibratedModel(params=PARAMS, settings=FitSettings(18.0, 12.0, 0.05, "A", 0), domain=None)


def _true_power(t_first: float, t_second: float, source: float, both: bool) -> float:
    return 1.4 + 0.02 * (t_first - 45.0) + (0.015 * (t_second - 45.0) if both else 0.0) + 0.03 * (source - 10.0)


def _window(start: datetime, minutes: int, t_first0: float, t_second0: float, source: float, both: bool,
            trace: DrawTrace) -> list[TankRow]:
    """Ten idle minutes, a run whose power follows the true law, ten idle minutes; states in the trace."""
    rows = []
    for i in range(minutes + 20):
        ts = start + i * M
        on = 10 <= i < 10 + minutes
        t1, t2 = t_first0 + 0.3 * i, t_second0 + 0.1 * i
        trace.minute_states[ts] = [t1, 40.0, t2, 50.0]  # coil order A: first node A_low, second B_low
        power = _true_power(t1, t2, source, both) + 0.05 if on else 0.05
        rows.append(TankRow(ts=ts, t_top_c=50.0, t_lower_c=t1, hp_electric_kw=power, mode="dhw" if on else "idle",
                            compressor_on=on, element_kw=0.0, brine_in_c=source if on else None))
    return rows


def _data(both: bool, weeks: int = 3) -> tuple[list[TankRow], list[list[TankRow]], DrawTrace]:
    trace = DrawTrace()
    windows = []
    for w in range(weeks):
        for k, (t1, t2, src) in enumerate([(25.0, 40.0, 8.0), (35.0, 30.0, 11.0), (30.0, 45.0, 13.0)]):
            windows.append(_window(MONDAY + timedelta(weeks=w, hours=3 * k), 40, t1 + w, t2 - w, src, both, trace))
    idle = [TankRow(ts=MONDAY + timedelta(weeks=w, days=3) + i * M, t_top_c=50.0, t_lower_c=30.0, hp_electric_kw=0.05,
                    mode="idle", compressor_on=False, element_kw=0.0, brine_in_c=None)
            for w in range(weeks) for i in range(70)]
    return [r for w in windows for r in w] + idle, windows, trace


def test_samples_are_the_coil_active_minutes_with_their_states() -> None:
    """Compressor power after aux, the coil nodes by coil order, and the source."""
    rows, windows, trace = _data(both=False)
    samples = window_samples(windows[0], trace, MODEL, aux_kw=0.05)
    assert len(samples) == 40
    first = samples[0]
    assert first.t_first == trace.minute_states[first.ts][0] and first.t_second == trace.minute_states[first.ts][2]
    assert first.power_kw == pytest.approx(_true_power(first.t_first, first.t_second, first.source, False))


def test_the_regressor_set_with_the_lower_held_out_error_is_chosen() -> None:
    """When power depends on both coil nodes, the two-node regressors win on held-out runs."""
    rows, windows, trace = _data(both=True)
    model, report = build_power_model(rows, windows, trace, MODEL)
    assert model.regressors == "both"
    assert report["held_out"]["both"]["relative_mae"] < 0.01 < report["held_out"]["first"]["relative_mae"]
    assert not report["strained"]


def test_without_a_second_node_effect_the_simpler_set_ties_and_wins() -> None:
    """Equal held-out error (within rounding) goes to the first-node regressors."""
    rows, windows, trace = _data(both=False)
    model, report = build_power_model(rows, windows, trace, MODEL)
    assert model.regressors == "first"
    assert report["held_out"]["first"]["relative_mae"] < 0.01


def test_predictions_are_clamped_to_the_fitted_ranges() -> None:
    """Regressors outside the fitted range are clamped and flagged; power stays in the observed range."""
    rows, windows, trace = _data(both=True)
    samples = [s for w in windows for s in window_samples(w, trace, MODEL, aux_kw=0.05)]
    model = fit_power(samples, "both")
    inside, clamped = model.predict(30.0, 40.0, 10.0)
    assert not clamped
    far, clamped = model.predict(90.0, 90.0, 30.0)
    assert clamped and model.power_range_kw[0] <= far <= model.power_range_kw[1]


def test_a_large_held_out_error_marks_the_model_strained() -> None:
    """More than 15 % relative per-run error is flagged, not blocking."""
    rows, windows, trace = _data(both=True)
    noisy = []
    for k, w in enumerate(windows):
        factor = (1.8, 1.0, 0.5)[k // 3]  # a different level per week: the held-out week is unpredictable
        noisy.append([r.model_copy(update={"hp_electric_kw": 0.05 + (r.hp_electric_kw - 0.05) * factor})
                      if r.compressor_on else r for r in w])
    rows = [r for w in noisy for r in w] + [r for r in rows if r.mode == "idle" and r.ts.isocalendar()[2] == 4]
    _, report = build_power_model(rows, noisy, trace, MODEL)
    assert report["strained"]


def test_power_model_round_trips_through_a_dict() -> None:
    """The model is stored with the cached artifacts."""
    model = PowerModel("both", (1.4, 0.02, 0.015, 0.03), {"t_first": (20.0, 50.0), "t_second": (25.0, 50.0),
                                                       "source": (8.0, 13.0)}, (1.0, 2.0))
    assert PowerModel.from_dict(model.to_dict()) == model


def test_overlapping_windows_do_not_duplicate_runs() -> None:
    """A window repeated (padding overlap) counts its minutes and runs once."""
    rows, windows, trace = _data(both=True)
    _, report = build_power_model(rows, windows, trace, MODEL)
    doubled_rows, doubled = rows, [w for w in windows for _ in range(2)]
    _, report2 = build_power_model(doubled_rows, doubled, trace, MODEL)
    assert report2["held_out"]["both"]["runs"] == report["held_out"]["both"]["runs"] == 9


def test_without_usable_folds_validation_is_reported_unavailable() -> None:
    """One ISO week only: no fold has training data; the model is fitted but unvalidated."""
    rows, windows, trace = _data(both=True, weeks=1)
    model, report = build_power_model(rows, windows, trace, MODEL)
    assert report["validation_available"] is False and report["strained"] is None
    assert model.regressors == "first"


def test_the_final_fit_uses_the_calibrated_auxiliary_power() -> None:
    """The simulation adds the calibrated aux back (R1), so the fit subtracts the same value."""
    rows, windows, trace = _data(both=True)
    other = CalibratedModel(params=PARAMS, settings=FitSettings(18.0, 12.0, 0.25, "A", 0), domain=None)
    model, _ = build_power_model(rows, windows, trace, other)
    assert model.power_range_kw[1] == pytest.approx(max(r.hp_electric_kw for r in rows if r.compressor_on) - 0.25)
