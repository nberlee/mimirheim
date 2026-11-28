"""Unit tests for scripts/dhw_benchmark/baselines.py: B0, B0_idle, B1, B1s and the daily block selection."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from zoneinfo import ZoneInfo

import pytest

from dhw_benchmark.baselines import B0, B0Idle, B1, select_blocks
from dhw_benchmark.loop import StepContext

AMS = ZoneInfo("Europe/Amsterdam")
Q = timedelta(minutes=15)


def _brute(prices: list[float], n: int, m: int) -> tuple[float, tuple[int, ...]]:
    """Exhaustive reference: cheapest selection of n quarters in blocks of at least m."""
    from itertools import combinations

    best: tuple[float, tuple[int, ...]] | None = None
    for combo in combinations(range(len(prices)), n):
        blocks, run = [], 1
        for a, b in zip(combo, combo[1:], strict=False):
            if b == a + 1:
                run += 1
            else:
                blocks.append(run)
                run = 1
        blocks.append(run)
        if min(blocks) < m:
            continue
        cost = sum(prices[i] for i in combo)
        if best is None or cost < best[0] - 1e-12:
            best = (cost, combo)
    assert best is not None
    return best


@pytest.mark.parametrize("n,m", [(2, 2), (3, 2), (4, 2), (5, 3), (6, 2)])
def test_the_selection_matches_an_exhaustive_search(n: int, m: int) -> None:
    """Exactly n quarters, blocks of at least m, minimum total, earliest on ties (spec §15.1)."""
    prices = [0.30, 0.10, 0.25, 0.05, 0.40, 0.12, 0.11, 0.35, 0.10, 0.20, 0.15, 0.50]
    selected = select_blocks(prices, n, m)
    cost, combo = _brute(prices, n, m)
    assert tuple(selected) == combo
    assert sum(prices[i] for i in selected) == pytest.approx(cost)


def test_a_block_at_the_end_of_the_day_also_needs_the_minimum_length() -> None:
    """The cheapest single quarter at the day's end cannot stand alone."""
    prices = [0.30, 0.30, 0.30, 0.20, 0.20, 0.01]
    assert select_blocks(prices, 2, 2) == [4, 5]
    assert select_blocks([0.3, 0.3, 0.1, 0.3, 0.05], 2, 2) in ([2, 3], [3, 4])


def test_ties_go_to_the_earliest_selection() -> None:
    """Equal totals: the lexicographically earliest set of quarters."""
    assert select_blocks([0.1, 0.1, 0.2, 0.1, 0.1], 2, 2) == [0, 1]


def test_invalid_selection_requests_are_rejected() -> None:
    """N below m, above the day's quarters, or m above 32 are refused (spec §15.3)."""
    with pytest.raises(ValueError):
        select_blocks([0.1] * 10, 1, 2)
    with pytest.raises(ValueError):
        select_blocks([0.1] * 10, 11, 2)
    with pytest.raises(ValueError):
        select_blocks([0.1] * 40, 33, 33)


def _ctx(solve: datetime, t_top: float, day_prices: dict[datetime, float]) -> StepContext:
    horizon = sorted(q for q in day_prices if q >= solve)
    published = [(q, p, 0.05) for q, p in sorted(day_prices.items())]
    return StepContext(
        solve_time=solve, horizon=horizon, import_price=[day_prices[q] for q in horizon],
        export_price=[0.05] * len(horizon), other_kw=[0.4] * len(horizon), pv_kw=[0.0] * len(horizon),
        draw_kwh=[0.0] * len(horizon), t_top_c=t_top, running=False, run_minutes=0, off_minutes=60, soc_kwh=30.0,
        source_c=10.0, tank_history_kw={}, published=published,
    )


def _day(date: tuple[int, int, int]) -> dict[datetime, float]:
    start = datetime(*date, 0, 0, tzinfo=AMS).astimezone(UTC)
    end = (datetime(*date, 0, 0, tzinfo=AMS) + timedelta(days=1)).astimezone(UTC)
    out, ts = {}, start
    while ts < end:
        hour = ts.astimezone(AMS).hour
        out[ts] = 0.10 if hour in (3, 4) else 0.30
        ts += Q
    return out


def test_b0_and_b0_idle_bands() -> None:
    """B0: one fixed band; B0_idle: 36/46, raised to 43/46 below 42.5 C at the top."""
    day = _day((2026, 11, 2))
    solve = min(day)
    assert {(s.band_low_c, s.band_high_c) for s in B0((40.0, 50.0)).decide(_ctx(solve, 45.0, day)).steps} == {(40.0, 50.0)}
    assert B0Idle().decide(_ctx(solve, 45.0, day)).steps[0].band_low_c == 36.0
    assert B0Idle().decide(_ctx(solve, 42.0, day)).steps[0].band_low_c == 43.0


def test_b1_heats_to_the_comfort_band_in_the_cheapest_blocks() -> None:
    """In-block quarters 45/50; others B0's band."""
    day = _day((2026, 11, 2))
    arm = B1(n=8, b0_band=(40.0, 50.0))
    steps = {s.ts: s for s in arm.decide(_ctx(min(day), 45.0, day)).steps}
    cheap = [q for q, p in day.items() if p == 0.10]
    assert all((steps[q].band_low_c, steps[q].band_high_c) == (45.0, 50.0) for q in cheap)
    assert all((s.band_low_c, s.band_high_c) == (40.0, 50.0) for q, s in steps.items() if q not in cheap)


def test_b1s_outside_its_blocks_heats_only_below_40_at_the_top() -> None:
    """B1s: outside blocks, B0's band only while the top is below 40 C; otherwise disabled."""
    day = _day((2026, 11, 2))
    solve = min(day)
    strict = B1(n=8, b0_band=(40.0, 50.0), strict=True)
    warm = strict.decide(_ctx(solve, 45.0, day)).steps[0]
    assert not warm.enabled
    cold = strict.decide(_ctx(solve, 38.0, day)).steps[0]
    assert cold.enabled and (cold.band_low_c, cold.band_high_c) == (40.0, 50.0)


def test_b1_selections_cover_dst_days() -> None:
    """A 25-hour local day has 100 quarters; the selection ranks all of them."""
    day = _day((2026, 10, 25))
    assert len(day) == 100
    arm = B1(n=8, b0_band=(40.0, 50.0))
    steps = arm.decide(_ctx(min(day), 45.0, day)).steps
    assert sum((s.band_low_c, s.band_high_c) == (45.0, 50.0) for s in steps) == 8



def test_a_partially_published_day_gets_no_selection() -> None:
    """A last day with only a few published quarters stops the steps instead of failing."""
    today = _day((2026, 11, 2))
    tomorrow = dict(list(_day((2026, 11, 3)).items())[:4])
    steps = B1(n=8, b0_band=(40.0, 50.0)).decide(_ctx(min(today), 45.0, {**today, **tomorrow})).steps
    assert len(steps) == len(today)
