"""Validation of arm N against the recorded behaviour (benchmark ticket 05; spec §12.8, plan T10, U3, U4).

N controlled the tank during the recorded period, so its simulation should
reproduce the recorded hot water electricity and run timing; the result is
reported, not tuned.

- Recorded starts: a compressor dhw run starts at a minute in dhw mode with
  the compressor on whose predecessor was not; the start is observed when
  that predecessor is recorded one minute earlier with a known mode other
  than dhw and legionella, or in dhw with the compressor off. An element
  stretch starts at a dhw minute with element power after a recorded
  minute at 0 kW. Other starts are counted as unobserved and not matched.
- Matching: simulated and recorded starts of the same source pair one to
  one, nearest first, within 90 minutes; unmatched starts on both sides are
  counted.
- Energy: recorded hot water electricity is the measured total minus the
  calibrated aux in recorded dhw minutes; simulated is all simulated tank
  compressor and element electricity; both over the same scored quarters,
  per local day; legionella is replayed and excluded on both sides.

This module compares; it does not simulate.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from datetime import date, datetime, timedelta
from statistics import median
from typing import Any

from dhw_benchmark.forecasts import LOCAL
from dhw_benchmark.inputs import TankRow
from dhw_benchmark.loop import ArmResult

MATCH_WINDOW = timedelta(minutes=90)
_MINUTE = timedelta(minutes=1)
Start = tuple[datetime, str]


def _compressor_dhw(row: TankRow | None) -> bool:
    return row is not None and row.mode == "dhw" and bool(row.compressor_on)


def _element_dhw(row: TankRow | None) -> bool:
    return row is not None and row.mode == "dhw" and (row.element_kw or 0.0) > 0.0


def recorded_starts(
    rows: Sequence[TankRow], start: datetime, end: datetime, quarters: set[datetime] | None = None
) -> tuple[list[Start], int]:
    """Observed recorded starts in a window, and the count of unobserved ones (plan U3).

    Args:
        rows: Minute rows in time order.
        start: Window start.
        end: Window end (exclusive).
        quarters: Only starts in these quarters count (the scored ones), or
            None for the whole window.

    Returns:
        ``(observed starts, unobserved count)``.
    """
    by_ts = {r.ts: r for r in rows}
    observed: list[Start] = []
    unobserved = 0
    for row in rows:
        if not start <= row.ts < end or (quarters is not None and _quarter(row.ts) not in quarters):
            continue
        prev = by_ts.get(row.ts - _MINUTE)
        if _compressor_dhw(row) and not _compressor_dhw(prev):
            known = prev is not None and (
                (prev.mode is not None and prev.mode not in ("dhw", "legionella"))
                or (prev.mode == "dhw" and prev.compressor_on is False)
            )
            if known:
                observed.append((row.ts, "compressor"))
            else:
                unobserved += 1
        if _element_dhw(row) and not _element_dhw(prev):
            if prev is not None and prev.element_kw == 0.0:
                observed.append((row.ts, "element"))
            else:
                unobserved += 1
    return observed, unobserved


@dataclass(frozen=True)
class StartMatch:
    """One-to-one matching of simulated and recorded starts.

    Attributes:
        matched: Absolute start difference of each matched pair, in minutes.
        unmatched_simulated: Simulated starts without a recorded partner.
        unmatched_recorded: Recorded starts without a simulated partner.
    """

    matched: list[float]
    unmatched_simulated: int
    unmatched_recorded: int


def match_starts(simulated: Sequence[Start], recorded: Sequence[Start]) -> StartMatch:
    """Pair starts of the same source one to one, nearest first, within 90 minutes.

    Args:
        simulated: Simulated starts.
        recorded: Observed recorded starts.

    Returns:
        The matching.
    """
    candidates = sorted(
        (abs((s[0] - r[0]).total_seconds()) / 60.0, i, j)
        for i, s in enumerate(simulated)
        for j, r in enumerate(recorded)
        if s[1] == r[1] and abs(s[0] - r[0]) <= MATCH_WINDOW
    )
    used_s: set[int] = set()
    used_r: set[int] = set()
    matched: list[float] = []
    for diff, i, j in candidates:
        if i in used_s or j in used_r:
            continue
        used_s.add(i)
        used_r.add(j)
        matched.append(diff)
    return StartMatch(matched, len(simulated) - len(used_s), len(recorded) - len(used_r))


def _quarter(ts: datetime) -> datetime:
    return ts - timedelta(minutes=ts.minute % 15, seconds=ts.second, microseconds=ts.microsecond)


def recorded_energy(rows: Sequence[TankRow], aux_kw: float, scored_quarters: set[datetime]) -> dict[date, float]:
    """Recorded hot water electricity per local day (plan U4).

    Args:
        rows: Minute rows.
        aux_kw: Calibrated auxiliary power, removed once.
        scored_quarters: The scored quarters of the comparison.

    Returns:
        kWh per local day.
    """
    out: dict[date, float] = {}
    for r in rows:
        if r.mode == "dhw" and r.hp_electric_kw is not None and _quarter(r.ts) in scored_quarters:
            day = r.ts.astimezone(LOCAL).date()
            out[day] = out.get(day, 0.0) + max(0.0, r.hp_electric_kw - aux_kw) / 60.0
    return out


def validate(result: ArmResult, rows: Sequence[TankRow], aux_kw: float) -> dict[str, Any]:
    """Arm N against the recorded runs and electricity over its scored quarters.

    Args:
        result: N's run.
        rows: Recorded minute rows.
        aux_kw: Calibrated auxiliary power.

    Returns:
        A JSON-ready report.
    """
    scored = {q.ts for q in result.quarters if q.scored}
    if not scored:
        return {"available": False}
    start, end = min(scored), max(scored) + timedelta(minutes=15)
    observed, unobserved = recorded_starts(rows, start, end, scored)
    simulated = [(ts, kind) for ts, kind, is_scored in result.starts if is_scored]
    matching = match_starts(simulated, observed)
    rec_energy = recorded_energy(rows, aux_kw, scored)
    sim_energy: dict[date, float] = {}
    for q in result.quarters:
        if q.scored:
            day = q.ts.astimezone(LOCAL).date()
            sim_energy[day] = sim_energy.get(day, 0.0) + q.totals.compressor_kwh + q.totals.element_kwh
    days = sorted(set(rec_energy) | set(sim_energy))
    errors = [abs(sim_energy.get(d, 0.0) - rec_energy.get(d, 0.0)) for d in days]
    return {
        "available": True,
        "recorded_starts_observed": len(observed),
        "recorded_starts_unobserved": unobserved,
        "simulated_starts": len(simulated),
        "matched": len(matching.matched),
        "unmatched_simulated": matching.unmatched_simulated,
        "unmatched_recorded": matching.unmatched_recorded,
        "median_abs_start_difference_min": median(matching.matched) if matching.matched else None,
        "recorded_kwh": sum(rec_energy.values()),
        "simulated_kwh": sum(sim_energy.values()),
        "daily_mae_kwh": sum(errors) / len(errors) if errors else None,
        "days": [{"date": d.isoformat(), "recorded_kwh": rec_energy.get(d, 0.0), "simulated_kwh": sim_energy.get(d, 0.0)}
                 for d in days],
    }
