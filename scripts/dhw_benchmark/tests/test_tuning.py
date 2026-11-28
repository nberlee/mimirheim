"""Unit tests for scripts/dhw_benchmark/tuning.py: B0's band and B1's N."""

from __future__ import annotations

from dataclasses import replace
from datetime import timedelta

from dhw_benchmark.loop import LoopSettings
from dhw_benchmark.tests.test_loop import T0, _inputs
from dhw_benchmark.tests.test_loop import _settings as _base_settings
from dhw_benchmark.tuning import B0_CANDIDATES, smallest_comfortable, tune_b0, tune_b1, with_window


def test_the_smallest_comfortable_candidate_wins_and_failure_falls_back() -> None:
    """Candidates are tried in order; the first without unmet heat is chosen; none: fallback, flagged."""
    unmet = {44.0: 0.3, 46.0: 0.0, 48.0: 0.0, 50.0: 0.0}
    choice = smallest_comfortable([44.0, 46.0, 48.0, 50.0], lambda c: unmet[c], fallback=50.0)
    assert (choice.value, choice.failed) == (46.0, False)
    assert choice.unmet_kwh == {44.0: 0.3, 46.0: 0.0}
    none = smallest_comfortable([44.0, 46.0], lambda c: 1.0, fallback=50.0)
    assert (none.value, none.failed) == (50.0, True)


def test_b0_candidates_follow_the_spec() -> None:
    """Spec §20: high 44-50 C in 2 K steps, low 10 K below."""
    assert B0_CANDIDATES == [(34.0, 44.0), (36.0, 46.0), (38.0, 48.0), (40.0, 50.0)]


def test_tuning_runs_the_loop_on_the_calibration_window() -> None:
    """The window replaces the scored period; B0 and B1 tuning return a choice with its unmet heat."""
    inputs = with_window(_inputs(days=3.0), T0 + timedelta(days=1), T0 + timedelta(days=2))
    assert (inputs.scored_start, inputs.scored_end) == (T0 + timedelta(days=1), T0 + timedelta(days=2))
    b0 = tune_b0(inputs, _settings)
    assert b0.value in B0_CANDIDATES and not b0.failed
    b1 = tune_b1(inputs, _settings, b0.value, m=2, strict=False)
    assert 2 <= b1.value <= 32


def _settings(band: tuple[float, float]) -> LoopSettings:
    return replace(_base_settings(), fallback_band_c=band)



def test_an_invalid_minimum_block_is_rejected_before_any_fallback() -> None:
    """Spec §15.3: m above 32 raises."""
    import pytest

    inputs = with_window(_inputs(), T0 + timedelta(days=1), T0 + timedelta(days=2))
    with pytest.raises(ValueError):
        tune_b1(inputs, _settings, (40.0, 50.0), m=33, strict=False)
