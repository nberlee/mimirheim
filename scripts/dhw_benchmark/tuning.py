"""Tuning of the baseline rules on the calibration weeks (benchmark ticket 05; spec §9, §20, §21, §13.4).

- B0's band: the lowest of the candidates (high 44, 46, 48, 50 C, low
  10 K below) whose run over the calibration weeks has no unmet draw heat;
  none qualifying: 40/50 C, reported as failing calibration.
- B1's and B1s's ``N`` (each tuned on its own): the smallest admissible
  ``N`` (``m`` to 32) without unmet draw heat; none: 32, failing.

A run is the full loop with the scored window set to the calibration
weeks; the fallback band of the loop is B0's band (the candidate itself
while B0 is tuned). Comfort means no unmet draw heat within 1e-9 kWh
(spec §14.2). The same procedure on the scored period gives B1's hindsight
oracle.

This module tunes; the rules live in ``baselines``.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass, field, replace
from datetime import datetime
from typing import Generic, TypeVar

from dhw_benchmark.baselines import B0, B1
from dhw_benchmark.loop import Controller, LoopSettings, SimInputs, run_arm

T = TypeVar("T")

B0_CANDIDATES: list[tuple[float, float]] = [(high - 10.0, high) for high in (44.0, 46.0, 48.0, 50.0)]
B0_FALLBACK = (40.0, 50.0)
N_MAX = 32
_COMFORT_KWH = 1e-9


@dataclass
class Choice(Generic[T]):
    """A tuning outcome.

    Attributes:
        value: The chosen candidate (or the fallback).
        failed: No candidate qualified.
        unmet_kwh: Unmet draw heat of every candidate tried, in order.
    """

    value: T
    failed: bool
    unmet_kwh: dict[T, float] = field(default_factory=dict)


def smallest_comfortable(candidates: Sequence[T], unmet: Callable[[T], float], fallback: T) -> Choice[T]:
    """The first candidate without unmet draw heat.

    Args:
        candidates: In order of preference (smallest first).
        unmet: Unmet draw heat of a candidate's run.
        fallback: The value when none qualifies.

    Returns:
        The choice, with the unmet heat of every candidate tried.
    """
    tried: dict[T, float] = {}
    for candidate in candidates:
        tried[candidate] = unmet(candidate)
        if tried[candidate] <= _COMFORT_KWH:
            return Choice(candidate, False, tried)
    return Choice(fallback, True, tried)


def with_window(inputs: SimInputs, start: datetime, end: datetime) -> SimInputs:
    """The inputs with the scored window replaced (calibration weeks or the scored period).

    Args:
        inputs: Prepared inputs.
        start: First scored quarter.
        end: End of scoring (exclusive).

    Returns:
        A copy with the new window.
    """
    return replace(inputs, scored_start=start, scored_end=end)


def _unmet(controller: Controller, inputs: SimInputs, settings: LoopSettings) -> float:
    result = run_arm(controller, inputs, settings)
    return sum(q.totals.unmet_kwh for q in result.quarters if q.scored)


def tune_b0(inputs: SimInputs, settings_for: Callable[[tuple[float, float]], LoopSettings]) -> Choice[tuple[float, float]]:
    """B0's band on the given window (spec §20, §21).

    Args:
        inputs: Inputs with the calibration window.
        settings_for: Loop settings with a given fallback band.

    Returns:
        The band.
    """
    return smallest_comfortable(
        B0_CANDIDATES, lambda band: _unmet(B0(band), inputs, settings_for(band)), fallback=B0_FALLBACK
    )


def tune_b1(
    inputs: SimInputs,
    settings_for: Callable[[tuple[float, float]], LoopSettings],
    b0_band: tuple[float, float],
    m: int,
    strict: bool,
) -> Choice[int]:
    """B1's (or, with ``strict``, B1s's) ``N`` on the given window (spec §13.4, §14.5).

    Args:
        inputs: Inputs with the window.
        settings_for: Loop settings with a given fallback band.
        b0_band: B0's tuned band.
        m: Minimum block length.
        strict: Tune B1s instead of B1.

    Returns:
        ``N``.

    Raises:
        ValueError: If ``m`` is outside 2-32 (spec §15.3: rejected before
            any fallback).
    """
    if not 2 <= m <= N_MAX:
        raise ValueError(f"minimum block length m must be 2-{N_MAX}, got {m}")
    settings = settings_for(b0_band)
    return smallest_comfortable(
        list(range(m, N_MAX + 1)),
        lambda n: _unmet(B1(n, b0_band, m=m, strict=strict), inputs, settings),
        fallback=N_MAX,
    )
