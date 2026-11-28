"""Baseline arms B0, B0_idle, B1 and B1s (benchmark ticket 05; spec §5, §15.1, §20).

- B0: one fixed band for every quarter (spec §20; the band is tuned by
  ``tuning``).
- B0_idle: the user's automation's idle rule, 36/46 C raised to 43/46 C
  while the top probe is below 42.5 C (reported as a variant).
- B1: per local day, the ``N`` quarters with the lowest total retail import
  price, in blocks of at least ``m`` consecutive quarters (dynamic
  programming, spec §15.1), heat to the comfort band 45/50 C; all other
  quarters keep B0's band.
- B1s: as B1 inside its blocks; outside them B0's band only while the top
  probe is below 40 C, otherwise hot water is disabled.

Every step is commanded (the rule's own band). A rule does not plan ahead:
its steps follow the selection and the current observation. The battery
setpoint comes from a pluggable planner (ticket 06; 0 kW until then, the
outputs then being provisional).

This module defines rules; tuning lives in ``tuning`` and N in ``automation``.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from datetime import UTC, date, datetime, time, timedelta

from dhw_benchmark.forecasts import LOCAL
from dhw_benchmark.loop import Schedule, ScheduleStep, StepContext

COMFORT_BAND_C = (45.0, 50.0)
IDLE_BAND_C = (36.0, 46.0)
IDLE_SAFETY_BAND_C = (43.0, 46.0)
IDLE_SAFETY_TOP_C = 42.5
STRICT_TOP_C = 40.0
MAX_BLOCK = 32
_TIE = 1e-12

BatteryPlanner = Callable[[StepContext], dict[datetime, float]]
"""Battery setpoint per horizon quarter (ticket 06); absent: 0 kW."""


def block_minimum(min_run_minutes: int | None) -> int:
    """The minimum block length ``m`` in quarters (spec §14.5; unknown minimum run: 2).

    Args:
        min_run_minutes: The appliance's minimum run, or None.

    Returns:
        ``max(2, ceil(min_run / 15))``.
    """
    return max(2, math.ceil((min_run_minutes or 0) / 15))


def select_blocks(prices: Sequence[float], n: int, m: int) -> list[int]:
    """Exactly ``n`` quarters in blocks of at least ``m``, minimum total price (spec §15.1).

    Dynamic programming over the quarters with state (quarters still to
    select, length of the current block capped at ``m``); a block may end only
    at length ``m`` or more, also at the end of the day. Among equal totals
    the lexicographically earliest selection wins: the reconstruction
    prefers selecting a quarter whenever that keeps the optimum.

    Args:
        prices: The day's retail import prices in time order.
        n: Quarters to select.
        m: Minimum block length.

    Returns:
        Selected indices in order.

    Raises:
        ValueError: If ``n < m``, ``n`` exceeds the day's quarters or
            ``m > 32`` (spec §15.3).
    """
    count = len(prices)
    if m > MAX_BLOCK or n < m or n > count:
        raise ValueError(f"invalid selection: n={n}, m={m}, quarters={count}")
    inf = math.inf
    # cost[i][rem][run]: cheapest completion from quarter i with rem to select and the current block at length run.
    cost = [[[inf] * (m + 1) for _ in range(n + 1)] for _ in range(count + 1)]
    for run in range(m + 1):
        cost[count][0][run] = 0.0 if run == 0 or run >= m else inf
    for i in range(count - 1, -1, -1):
        for rem in range(n + 1):
            for run in range(m + 1):
                best = inf
                if rem > 0:
                    best = prices[i] + cost[i + 1][rem - 1][min(run + 1, m)]
                if run == 0 or run >= m:
                    best = min(best, cost[i + 1][rem][0])
                cost[i][rem][run] = best
    if math.isinf(cost[0][n][0]):
        raise ValueError(f"no feasible selection: n={n}, m={m}, quarters={count}")
    selected, rem, run = [], n, 0
    for i in range(count):
        target = cost[i][rem][run]
        if rem > 0 and abs(prices[i] + cost[i + 1][rem - 1][min(run + 1, m)] - target) <= _TIE:
            selected.append(i)
            rem, run = rem - 1, min(run + 1, m)
        else:
            run = 0
    return selected


def _local_date(ts: datetime) -> date:
    return ts.astimezone(LOCAL).date()


def _quarters_in_day(day: date) -> int:
    """Quarters in a local day (92, 96 or 100 across DST)."""
    start = datetime.combine(day, time(0), tzinfo=LOCAL)
    end = datetime.combine(day + timedelta(days=1), time(0), tzinfo=LOCAL)
    return int((end.astimezone(UTC) - start.astimezone(UTC)) / timedelta(minutes=15))


class B0:
    """One fixed band (spec §20).

    Args:
        band: ``(low, high)``.
        battery: Battery planner, or None for 0 kW.
    """

    perfect_information = False

    def __init__(self, band: tuple[float, float], battery: BatteryPlanner | None = None) -> None:
        self.band = band
        self._battery = battery

    def decide(self, ctx: StepContext) -> Schedule:
        """Every horizon quarter at the fixed band."""
        kw = self._battery(ctx) if self._battery else {}
        return Schedule("ok", [ScheduleStep(q, *self.band, battery_kw=kw.get(q, 0.0)) for q in ctx.horizon])


class B0Idle:
    """The user's automation's idle rule: 36/46, or 43/46 while the top probe is below 42.5 C.

    Args:
        battery: Battery planner, or None for 0 kW.
    """

    perfect_information = False

    def __init__(self, battery: BatteryPlanner | None = None) -> None:
        self._battery = battery

    def decide(self, ctx: StepContext) -> Schedule:
        """The idle band chosen on the current top probe, for every horizon quarter."""
        band = IDLE_SAFETY_BAND_C if ctx.t_top_c < IDLE_SAFETY_TOP_C else IDLE_BAND_C
        kw = self._battery(ctx) if self._battery else {}
        return Schedule("ok", [ScheduleStep(q, *band, battery_kw=kw.get(q, 0.0)) for q in ctx.horizon])


class B1:
    """Cheapest blocks per local day (spec §5, §15.1); ``strict`` gives B1s.

    Args:
        n: Quarters selected per day.
        b0_band: B0's band, used outside the blocks.
        m: Minimum block length (``block_minimum``).
        strict: B1s: outside the blocks heat only while the top is below 40 C.
        battery: Battery planner, or None for 0 kW.
    """

    perfect_information = False

    def __init__(
        self,
        n: int,
        b0_band: tuple[float, float],
        m: int = 2,
        strict: bool = False,
        battery: BatteryPlanner | None = None,
    ) -> None:
        self.n, self.b0_band, self.m, self.strict = n, b0_band, m, strict
        self._battery = battery
        self._selection: dict[date, set[datetime]] = {}

    def reset(self) -> None:
        """Forget cached daily selections (segment start)."""
        self._selection.clear()

    def _blocks(self, day: date, published: Sequence[tuple[datetime, float, float]]) -> set[datetime] | None:
        """The day's selected quarters, computed once from the whole published day.

        A day whose prices are not all published (a partial last day of the
        data) has no selection; steps stop there.
        """
        if day not in self._selection:
            quarters = [(q, p) for q, p, _ in published if _local_date(q) == day]
            if len(quarters) != _quarters_in_day(day) or len(quarters) < self.n:
                return None
            chosen = select_blocks([p for _, p in quarters], self.n, self.m)
            self._selection[day] = {quarters[i][0] for i in chosen}
        return self._selection[day]

    def decide(self, ctx: StepContext) -> Schedule:
        """Comfort band in the day's blocks, B0's band (B1) or the strict rule (B1s) elsewhere."""
        kw = self._battery(ctx) if self._battery else {}
        steps = []
        for q in ctx.horizon:
            blocks = self._blocks(_local_date(q), ctx.published)
            if blocks is None:
                break
            if q in blocks:
                steps.append(ScheduleStep(q, *COMFORT_BAND_C, battery_kw=kw.get(q, 0.0)))
            elif not self.strict or ctx.t_top_c < STRICT_TOP_C:
                steps.append(ScheduleStep(q, *self.b0_band, battery_kw=kw.get(q, 0.0)))
            else:
                steps.append(ScheduleStep(q, *self.b0_band, battery_kw=kw.get(q, 0.0), enabled=False))
        return Schedule("ok", steps)
