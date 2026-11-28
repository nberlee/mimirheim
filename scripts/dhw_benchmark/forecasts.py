"""Information available to planners at a solve time (ticket 04, step 4d; spec §2, plan R6, R8).

- Prices: day D+1 becomes visible at 13:00 local on day D; the horizon ends
  at the local midnight after the last visible day (spec §2).
- Same-hour forecaster: the forecast for a quarter is the mean of the same
  local hour and day type (weekday or weekend) over the 14 days before the
  refit time, 00:00 local of the solve day (spec §2). An empty bin falls
  back to the same local hour over all day types, then to the lookback
  mean, then to 0; fallbacks are counted (plan R6). History spans segments.
  It serves the "other electricity" forecast (plan R8), the draw forecast
  (reduced scope, plan 4d) and the baseline arms' load history (plan S4).

This module answers what a planner may know; it does not simulate.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from datetime import UTC, datetime, time, timedelta
from zoneinfo import ZoneInfo

LOCAL = ZoneInfo("Europe/Amsterdam")
PUBLICATION_HOUR = 13


def _local_midnight(day: datetime) -> datetime:
    """UTC instant of local midnight at the start of ``day``'s local date."""
    return datetime.combine(day.astimezone(LOCAL).date(), time(0), tzinfo=LOCAL).astimezone(UTC)


def price_horizon_end(solve_time: datetime) -> datetime:
    """End of the visible price horizon at a solve time (spec §2).

    Args:
        solve_time: The solve time (UTC).

    Returns:
        The local midnight after the last visible local day, in UTC.
    """
    local = solve_time.astimezone(LOCAL)
    days_ahead = 2 if local.hour >= PUBLICATION_HOUR else 1
    end_date = local.date() + timedelta(days=days_ahead)
    return datetime.combine(end_date, time(0), tzinfo=LOCAL).astimezone(UTC)


def _bin(ts: datetime) -> tuple[int, bool]:
    local = ts.astimezone(LOCAL)
    return local.hour, local.weekday() >= 5


class SameHourForecaster:
    """Same local hour and day type mean over a lookback before 00:00 local of the solve day.

    Args:
        history: Values per quarter start (UTC), any length; only values
            before each refit time are used.
        lookback_days: Days of history before the refit time.
    """

    def __init__(self, history: Mapping[datetime, float], lookback_days: int = 14) -> None:
        self._history = dict(history)
        self._lookback = timedelta(days=lookback_days)
        self._fitted_at: datetime | None = None
        self._bins: dict[tuple[int, bool], float] = {}
        self._hours: dict[int, float] = {}
        self._mean: float | None = None
        self.fallbacks = {"pooled_hour": 0, "mean": 0, "zero": 0}

    def update(self, ts: datetime, value: float) -> None:
        """Add or replace one history value (an arm's own simulated history).

        Args:
            ts: Quarter start.
            value: The value.
        """
        self._history[ts] = value

    def _refit(self, refit: datetime) -> None:
        local_day = refit.astimezone(LOCAL).date() - self._lookback
        start = datetime.combine(local_day, time(0), tzinfo=LOCAL).astimezone(UTC)  # whole local days (DST)
        window = [(ts, v) for ts, v in self._history.items() if start <= ts < refit]
        bins: dict[tuple[int, bool], list[float]] = {}
        hours: dict[int, list[float]] = {}
        for ts, v in window:
            key = _bin(ts)
            bins.setdefault(key, []).append(v)
            hours.setdefault(key[0], []).append(v)
        self._bins = {k: sum(v) / len(v) for k, v in bins.items()}
        self._hours = {k: sum(v) / len(v) for k, v in hours.items()}
        self._mean = sum(v for _, v in window) / len(window) if window else None
        self._fitted_at = refit

    def forecast(self, solve_time: datetime, quarters: Iterable[datetime]) -> list[float]:
        """Forecast quarters at a solve time.

        Args:
            solve_time: The solve time (UTC); the refit time is 00:00 local
                of its day.
            quarters: Quarter starts to forecast.

        Returns:
            One value per quarter.
        """
        refit = _local_midnight(solve_time)
        if self._fitted_at != refit:
            self._refit(refit)
        out = []
        for ts in quarters:
            key = _bin(ts)
            if key in self._bins:
                out.append(self._bins[key])
            elif key[0] in self._hours:
                self.fallbacks["pooled_hour"] += 1
                out.append(self._hours[key[0]])
            elif self._mean is not None:
                self.fallbacks["mean"] += 1
                out.append(self._mean)
            else:
                self.fallbacks["zero"] += 1
                out.append(0.0)
        return out
