"""The PV forecast for the planners: Open-Meteo's archived forecast with the user's arrays (ticket 04, R5).

The PV helper's own configuration loader and ``fetch_array`` compute the
forecast exactly as production does (planes, horizons, shading, inverter
clamps). Only the amount of elapsed forecast differs: the helper keeps one
hour, the benchmark asks for whole days back (the library allows up to 92),
by raising ``past_hours`` on a copy of the helper's API settings. The result
is Open-Meteo's stitched past forecast, labelled "archived best forecast"
(spec §2).

Fetched past quarters are cached in ``pv_forecast.csv``; later fetches only
add quarters not yet cached, never overwrite, and quarters at or after the
fetch time (a live forecast) are not cached. Quarters the archive cannot
supply (older than its window at fetch time) fall back to a slope through
the origin of recorded PV on ``weather.csv`` irradiance, fitted on the
chronological calibration weeks, flagged by source.

The fetch sends the user's array coordinates to Open-Meteo, as the
production helper does; the user agreed to it on 2026-11-28.
"""

from __future__ import annotations

import asyncio
import csv
from collections.abc import Iterable, Mapping
from datetime import datetime
from pathlib import Path

import yaml

from pv_openmeteo.config import PvOpenMeteoConfig
from pv_openmeteo.fetcher import fetch_array

MAX_PAST_DAYS = 92


def fetch_archive(pv_config: Path, days: int) -> dict[datetime, float]:
    """Fetch the archived forecast of every array, summed, through the helper's code.

    Args:
        pv_config: The PV helper's configuration file.
        days: Days of elapsed forecast to request (at most 92).

    Returns:
        Mean kW per quarter start, summed over the arrays; only quarters
        every array returned (an incomplete total is left to the fallback).

    Raises:
        ValueError: If more than 92 days are requested.
    """
    if not 1 <= days <= MAX_PAST_DAYS:
        raise ValueError(f"days must be 1-{MAX_PAST_DAYS}, got {days}")
    config = PvOpenMeteoConfig.model_validate(yaml.safe_load(pv_config.read_text()))
    api = config.open_meteo.model_copy(update={"past_hours": days * 24.0})
    per_array = [asyncio.run(fetch_array(array=array, api=api)) for array in config.arrays.values()]
    common = set.intersection(*(set(s) for s in per_array)) if per_array else set()
    return {ts: sum(s[ts] for s in per_array) for ts in sorted(common)}


def merge_cache(path: Path, new: Mapping[datetime, float], fetched_at: datetime) -> dict[datetime, float]:
    """Add newly fetched past quarters to the cache without overwriting cached ones.

    Quarters starting at or after the fetch time are a live forecast, not
    the archive, and are not cached (a later fetch archives them).

    Args:
        path: The cache CSV.
        new: Newly fetched values.
        fetched_at: When the fetch ran (UTC).

    Returns:
        The merged series (also written to the cache).
    """
    cached: dict[datetime, float] = {}
    if path.exists():
        with path.open() as f:
            cached = {datetime.fromisoformat(r["ts"]): float(r["pv_kw"]) for r in csv.DictReader(f)}
    merged = {**{ts: v for ts, v in new.items() if ts not in cached and ts < fetched_at}, **cached}
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["ts", "pv_kw"])
        for ts in sorted(merged):
            writer.writerow([ts.isoformat(), repr(merged[ts])])
    return dict(sorted(merged.items()))


def fit_irradiance_model(actual_kw: Mapping[datetime, float], gti_w_m2: Mapping[datetime, float]) -> float | None:
    """Slope through the origin of recorded PV on forecast irradiance.

    Args:
        actual_kw: Recorded PV per quarter (calibration weeks).
        gti_w_m2: Forecast irradiance per quarter.

    Returns:
        kW per W/m2, or None when no quarter overlaps with positive
        irradiance (the fallback is then unavailable, not zero).
    """
    pairs = [(gti_w_m2[ts], kw) for ts, kw in actual_kw.items() if ts in gti_w_m2]
    denominator = sum(g * g for g, _ in pairs)
    return sum(g * kw for g, kw in pairs) / denominator if denominator > 0.0 else None


def pv_series(
    archive: Mapping[datetime, float],
    gti_w_m2: Mapping[datetime, float],
    slope: float | None,
    quarters: Iterable[datetime],
) -> dict[datetime, tuple[float, str]]:
    """The planners' PV forecast per quarter with its source.

    Args:
        archive: Cached archived forecast.
        gti_w_m2: Forecast irradiance (fallback input).
        slope: The irradiance model, or None when it could not be fitted.
        quarters: The quarters needed.

    Returns:
        Per quarter ``(kW, source)`` with source ``archive``, ``irradiance``
        or ``missing`` (0 kW).
    """
    out: dict[datetime, tuple[float, str]] = {}
    for ts in quarters:
        if ts in archive:
            out[ts] = (archive[ts], "archive")
        elif ts in gti_w_m2 and slope is not None:
            out[ts] = (slope * gti_w_m2[ts], "irradiance")
        else:
            out[ts] = (0.0, "missing")
    return out
