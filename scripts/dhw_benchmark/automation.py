"""Arm N: the user's current hot water automation, reimplemented (benchmark ticket 05; spec §5, §23).

Reimplemented from the automation's source (read-only, 2026-11-28; generic
names only). Every quarter from 09:00 to 22:45 local it picks a level and
sets the appliance; outside those hours the appliance keeps its setting.

Level selection (as the source's planner function): level ``L`` (1-3)
needs PV thresholds 2.2 / 3.2 / 6.6 kW; its target for the heating estimate
is 50 / 55 / 59 C (level 0: 45 C). A level is reachable from an upcoming
quarter when the next ``ceil(max(target - T_lower, 1) x 3.9 / 15)``
quarters of the day each qualify: PV at or above the threshold, or for
level 1 a cheap quarter (among the 12 cheapest of the day's priced quarters
and at least 0.02 EUR/kWh below the upper median of the visible prices),
or for levels up to 3 a quarter in a negative-price block of at least two
quarters. The level is the highest reachable now; the peak is reached when
no higher level is reachable later today; a low-solar day has no quarter of
at least 800 W.

Settings (the downstream decision tree, ticket 05 plan T2 and U2), in order:
outside the schedule nothing changes; level 3 at the peak: element-only,
48/53; level 2 or 1 at the peak: compressor, 48/53 or 45/50; level 0 at the
peak: with PV above 500 W, a low-solar day or the sun down, 43/46 enabled
when the top probe is below 42.5 C, otherwise 36/46 with the hot water
enable unchanged, else hot water disabled; waiting (peak not reached):
above 500 W and nothing reachable today 36/46 (enable unchanged), at or
below 500 W disabled, otherwise unchanged. Within the schedule anything but
the element branch runs the compressor.

The automation's own default and safety bands (36/46, 43/46) and the
hand-over band are uncommanded steps, so starts under them count as
backstop starts (plan T11). Not reproduced: the "other appliances running"
interlock (treated as clear) and the legionella levels (legionella is
replayed in every arm). The archived PV forecast replaces the live one.

This module is a controller; validation lives in ``validation``.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, replace
from datetime import UTC, datetime, time, timedelta

from dhw_benchmark.forecasts import LOCAL
from dhw_benchmark.loop import Schedule, ScheduleStep, StepContext

MINUTES_PER_K = 3.9
LEVEL_MIN_W = (0.0, 2200.0, 3200.0, 6600.0)
LEVEL_TARGET_C = (45.0, 50.0, 55.0, 59.0)
PRICE_LEVEL_MAX = 1
PRICE_SLOTS = 12
PRICE_MARGIN = 0.02
NEGATIVE_LEVEL_MAX = 3
NEGATIVE_MIN_SLOTS = 2
LOW_SOLAR_W = 800.0
LOW_POWER_W = 500.0
SAFETY_TOP_C = 42.5
SUN_DOWN_ELEVATION = -0.3
SCHEDULE = (time(9, 0), time(22, 45))
QUARTER = timedelta(minutes=15)


def upper_median(values: list[float]) -> float:
    """The source's median: the value at index floor(n/2) of the sorted values.

    Args:
        values: At least one value.

    Returns:
        The upper middle value.
    """
    ordered = sorted(values)
    return ordered[len(ordered) // 2]


def solar_elevation(ts: datetime, latitude: float, longitude: float) -> float:
    """Apparent solar elevation in degrees (NOAA approximation, without refraction).

    Args:
        ts: The instant (aware).
        latitude: Degrees north.
        longitude: Degrees east.

    Returns:
        Elevation above the horizon in degrees.
    """
    utc = ts.astimezone(UTC)
    day = utc.timetuple().tm_yday
    hour = utc.hour + utc.minute / 60.0 + utc.second / 3600.0
    gamma = 2.0 * math.pi / 365.0 * (day - 1 + (hour - 12.0) / 24.0)
    eqtime = 229.18 * (0.000075 + 0.001868 * math.cos(gamma) - 0.032077 * math.sin(gamma)
                       - 0.014615 * math.cos(2 * gamma) - 0.040849 * math.sin(2 * gamma))
    decl = (0.006918 - 0.399912 * math.cos(gamma) + 0.070257 * math.sin(gamma) - 0.006758 * math.cos(2 * gamma)
            + 0.000907 * math.sin(2 * gamma) - 0.002697 * math.cos(3 * gamma) + 0.00148 * math.sin(3 * gamma))
    true_solar_minutes = hour * 60.0 + eqtime + 4.0 * longitude
    hour_angle = math.radians(true_solar_minutes / 4.0 - 180.0)
    lat = math.radians(latitude)
    cos_zenith = math.sin(lat) * math.sin(decl) + math.cos(lat) * math.cos(decl) * math.cos(hour_angle)
    return 90.0 - math.degrees(math.acos(max(-1.0, min(1.0, cos_zenith))))


@dataclass(frozen=True)
class _State:
    """The appliance setting the automation leaves between its runs."""

    band: tuple[float, float]
    enabled: bool
    source: str
    commanded: bool


class Automation:
    """Arm N.

    Args:
        fallback_band: B0's band, the setting at the hand-over from warm-up.
        site: ``(latitude, longitude)`` for the sun's elevation.
        battery: Battery planner, or None for 0 kW (ticket 06).
    """

    perfect_information = False
    observes_lower_probe = True

    def __init__(self, fallback_band: tuple[float, float], site: tuple[float, float], battery=None) -> None:  # noqa: ANN001
        self._fallback = fallback_band
        self._site = site
        self._battery = battery
        self.reset()

    def reset(self) -> None:
        """Take the hand-over setting: B0's band, hot water enabled, compressor (plan U1)."""
        self._state = _State(self._fallback, True, "compressor", False)

    def decide(self, ctx: StepContext) -> Schedule:
        """Update the setting at the solve and repeat it over the horizon (plan T2, T3)."""
        local = ctx.solve_time.astimezone(LOCAL).time()
        if SCHEDULE[0] <= local <= SCHEDULE[1]:
            self._state = self._step(ctx)
        s = self._state
        kw = self._battery(ctx) if self._battery else {}
        steps = [
            ScheduleStep(q, s.band[0], s.band[1], source=s.source, battery_kw=kw.get(q, 0.0),  # type: ignore[arg-type]
                         commanded=s.commanded, enabled=s.enabled)
            for q in ctx.horizon
        ]
        return Schedule("ok", steps)

    def _step(self, ctx: StepContext) -> _State:
        entries = sorted((ts, kw * 1000.0) for ts, kw in ctx.day_pv_kw.items())
        upcoming = [(ts, w) for ts, w in entries if ts >= ctx.solve_time]
        prices = dict(zip(ctx.horizon, ctx.import_price, strict=True))
        t_lower = ctx.t_lower_c if ctx.t_lower_c is not None else ctx.t_top_c
        cheap: set[datetime] = set()
        if prices:
            median = upper_median(list(prices.values()))
            ranked = sorted((ts for ts, _ in entries if ts in prices), key=lambda t: prices[t])[:PRICE_SLOTS]
            cheap = {t for t in ranked if prices[t] <= median - PRICE_MARGIN}
        negative_raw = sorted(ts for ts, _ in entries if ts in prices and prices[ts] < 0.0)
        negative: set[datetime] = set()
        i = 0
        while i < len(negative_raw):
            j = i
            while j + 1 < len(negative_raw) and negative_raw[j + 1] - negative_raw[j] == QUARTER:
                j += 1
            if j - i + 1 >= NEGATIVE_MIN_SLOTS:
                negative.update(negative_raw[i : j + 1])
            i = j + 1

        def reachable(start: int, level: int) -> bool:
            diff = max(LEVEL_TARGET_C[level] - t_lower, 1.0)
            needed = math.ceil(diff * MINUTES_PER_K / 15.0) or 1
            if len(upcoming) < start + needed:
                return False
            for ts, w in upcoming[start : start + needed]:
                if w >= LEVEL_MIN_W[level]:
                    continue
                if level <= PRICE_LEVEL_MAX and ts in cheap:
                    continue
                if level <= NEGATIVE_LEVEL_MAX and ts in negative:
                    continue
                return False
            return True

        level = 0
        if upcoming:
            for candidate in range(4):
                if reachable(0, candidate):
                    level = candidate
        higher = any(reachable(j, high) for j in range(1, len(upcoming)) for high in range(level + 1, 4))
        max_level = max([level, *(lv for j in range(len(upcoming)) for lv in range(4) if reachable(j, lv))])
        low_solar_day = not any(w >= LOW_SOLAR_W for _, w in entries)
        power_now = upcoming[0][1] if upcoming else 0.0
        sun_down = solar_elevation(ctx.solve_time, *self._site) < SUN_DOWN_ELEVATION
        peak = not higher
        prev = self._state

        if level == 3 and peak:
            return _State((48.0, 53.0), True, "element", True)
        if peak and level in (1, 2):
            return _State((48.0, 53.0) if level == 2 else (45.0, 50.0), True, "compressor", True)
        if peak:  # level 0
            if power_now > LOW_POWER_W or low_solar_day or sun_down:
                if ctx.t_top_c < SAFETY_TOP_C:
                    return _State((43.0, 46.0), True, "compressor", False)
                return _State((36.0, 46.0), prev.enabled, "compressor", False)
            return replace(prev, enabled=False, source="compressor")
        if power_now > LOW_POWER_W and max_level < 1:
            return _State((36.0, 46.0), prev.enabled, "compressor", False)
        if power_now <= LOW_POWER_W:
            return replace(prev, enabled=False, source="compressor")
        return replace(prev, source="compressor")
