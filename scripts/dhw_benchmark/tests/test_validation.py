"""Unit tests for scripts/dhw_benchmark/validation.py: arm N against the recorded runs."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta

import pytest

from dhw_benchmark.inputs import TankRow
from dhw_benchmark.validation import match_starts, recorded_energy, recorded_starts

T0 = datetime(2026, 11, 2, 8, 0, tzinfo=UTC)
M = timedelta(minutes=1)


def _row(i: int, mode: str | None = "idle", on: bool | None = False, hp: float = 0.05, element: float = 0.0) -> TankRow:
    return TankRow(ts=T0 + i * M, t_top_c=45.0, t_lower_c=30.0, hp_electric_kw=hp, mode=mode, compressor_on=on,
                   element_kw=element, brine_in_c=None)


def test_observed_starts_include_mode_switches_and_exclude_unknown_predecessors() -> None:
    """U3: from idle, from space heating with the compressor on, and dhw with the compressor off are
    observed; after a data gap or an unknown mode the start is unobserved."""
    rows = [_row(0), _row(1, "dhw", True, 1.5), _row(2, "dhw", True, 1.5), _row(3)]
    rows += [_row(10, "space_heating", True, 2.0), _row(11, "dhw", True, 1.5), _row(12)]
    rows += [_row(20, "dhw", False), _row(21, "dhw", True, 1.5), _row(22)]
    rows += [_row(31, "dhw", True, 1.5), _row(32)]  # minute 30 missing
    rows += [_row(40, None, None), _row(41, "dhw", True, 1.5), _row(42)]
    rows += [_row(50), _row(51, "dhw", False, 6.25, element=6.2), _row(52)]
    observed, unobserved = recorded_starts(rows, T0, T0 + timedelta(hours=1))
    assert observed == [(T0 + 1 * M, "compressor"), (T0 + 11 * M, "compressor"), (T0 + 21 * M, "compressor"),
                        (T0 + 51 * M, "element")]
    assert unobserved == 2


def test_starts_match_one_to_one_nearest_first_within_90_minutes() -> None:
    """T10: each recorded start pairs with at most one simulated start; unmatched ones are counted."""
    rec = [(T0, "compressor"), (T0 + timedelta(hours=3), "compressor"), (T0 + timedelta(hours=8), "element")]
    sim = [(T0 + timedelta(minutes=20), "compressor"), (T0 + timedelta(minutes=25), "compressor"),
           (T0 + timedelta(hours=5), "compressor")]
    result = match_starts(sim, rec)
    assert result.matched == [20.0]
    assert (result.unmatched_simulated, result.unmatched_recorded) == (2, 2)


def test_recorded_energy_is_total_minus_aux_in_dhw_minutes_of_scored_quarters() -> None:
    """U4: measured total minus the calibrated aux, removed once, over recorded dhw minutes."""
    rows = [_row(i, "dhw", True, 1.55) for i in range(15)] + [_row(15 + i, "legionella", True, 7.0) for i in range(15)]
    energy = recorded_energy(rows, aux_kw=0.05, scored_quarters={T0, T0 + timedelta(minutes=15)})
    assert sum(energy.values()) == pytest.approx(15 * 1.5 / 60)


def test_starts_outside_the_scored_quarters_are_not_counted() -> None:
    """An unobserved start in an unscored warm-up quarter does not count (T10)."""
    rows = [_row(1, "dhw", True, 1.5), _row(2)] + [_row(20), _row(21, "dhw", True, 1.5), _row(22)]
    observed, unobserved = recorded_starts(rows, T0, T0 + timedelta(hours=1), quarters={T0 + timedelta(minutes=15)})
    assert observed == [(T0 + 21 * M, "compressor")] and unobserved == 0
