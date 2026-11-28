"""Per-arm output: the quarter table and the summary (ticket 04, step 4e).

``quarters.csv`` holds one row per simulated quarter; ``summary.json`` the
totals over scored quarters: the marginal energy-cost proxy of the run's
tariff scenario (spec §22), the net-metering sensitivity for the current
tariff (spec §14.5), the terminal valuation per segment raw and adjusted
(spec §12.6), comfort (unmet heat and minutes, spec §14.2), heat-pump
electricity by part, counters (starts, backstop starts, interruptions,
violations, clamp minutes), schedule provenance, flags, solve statistics
and coverage.

This module reports; it does not simulate.
"""

from __future__ import annotations

import csv
import json
from collections import Counter
from dataclasses import fields
from datetime import datetime
from pathlib import Path
from statistics import median
from typing import Any

from dhw_benchmark.appliance import QuarterTotals
from dhw_benchmark.harness import TariffScenario
from dhw_benchmark.loop import QUARTER, ArmResult
from dhw_benchmark.scoring import net_metering_cost

_TOTAL_FIELDS = [f.name for f in fields(QuarterTotals) if f.type in ("float", "int", float, int)]
_FILL_FLAGS = {"bridged", "price_held", "draw_forecast_fill", "replay_filled", "minute_missing"}
"""Flags of a quarter filled under spec §14.3; a quarter counts once however many apply."""


def summarize(
    result: ArmResult, tariff_scenario: TariffScenario, scored_start: datetime, scored_end: datetime
) -> dict[str, Any]:
    """Totals over the scored quarters of one arm.

    Args:
        result: The arm's run.
        tariff_scenario: The tariff scenario the run used.
        scored_start: First quarter of the scoring window.
        scored_end: End of the scoring window (exclusive).

    Returns:
        A JSON-ready summary, with coverage: the window, the quarters it
        holds, the scored ones, and the excluded hours split into warm-up
        and gaps or unsimulated time (spec §12.7).
    """
    scored = [q for q in result.quarters if q.scored]
    totals = {name: sum(getattr(q.totals, name) for q in scored) for name in _TOTAL_FIELDS}
    cost = sum(q.settlement.cost_eur for q in scored)
    terminal = sum(t.total_eur for t in result.terminal)
    by_segment: dict[int, list] = {}
    for q in scored:
        by_segment.setdefault(q.segment, []).append(q.settlement)
    solves = [s for s in result.solves]
    seconds = [s["seconds"] for s in solves]
    summary: dict[str, Any] = {
        "tariff_scenario": tariff_scenario,
        "scored_quarters": len(scored),
        "segments": len({q.segment for q in result.quarters}),
        "cost_eur": cost,
        "terminal_eur": terminal,
        "cost_adjusted_eur": cost - terminal,
        "terminal": [{"tank_heat_kwh": t.tank_heat_kwh, "tank_eur": t.tank_eur, "battery_kwh": t.battery_kwh,
                      "battery_eur": t.battery_eur} for t in result.terminal],
        "import_kwh": sum(q.settlement.import_kwh for q in scored),
        "export_kwh": sum(q.settlement.export_kwh for q in scored),
        "totals": totals,
        "provenance": dict(Counter(q.provenance for q in scored)),
        "flags": dict(Counter(f for q in scored for f in q.flags)),
        "solves": {
            "count": len(solves),
            "failed": sum(1 for s in solves if s["status"] != "ok"),
            "median_seconds": median(seconds) if seconds else None,
            "max_seconds": max(seconds) if seconds else None,
        },
        "forecaster_fallbacks": result.forecaster_fallbacks,
        "cost_label": "marginal energy-cost proxy",
        "coverage": _coverage(result, scored_start, scored_end),
    }
    if tariff_scenario == "current":
        summary["net_metering_cost_eur"] = sum(net_metering_cost(s) for s in by_segment.values())
    return summary


def _coverage(result: ArmResult, scored_start: datetime, scored_end: datetime) -> dict[str, Any]:
    window = int((scored_end - scored_start) / QUARTER) if scored_end > scored_start else 0
    in_window = [q for q in result.quarters if scored_start <= q.ts < scored_end]
    scored = sum(q.scored for q in in_window)
    warmup = sum(q.provenance == "warmup" for q in in_window)
    return {
        "scored_start": scored_start.isoformat(),
        "scored_end": scored_end.isoformat(),
        "window_quarters": window,
        "scored_quarters": scored,
        "excluded_hours_warmup": warmup / 4.0,
        "excluded_hours_gaps": (window - scored - warmup) / 4.0,
        "bridged_quarters": sum(bool(_FILL_FLAGS & set(q.flags)) for q in in_window if q.scored),
    }


def write_outputs(
    directory: Path, result: ArmResult, tariff_scenario: TariffScenario, scored_start: datetime, scored_end: datetime
) -> dict[str, Any]:
    """Write ``quarters.csv``, ``starts.csv``, ``solves.json`` and ``summary.json`` for one arm.

    Args:
        directory: Output directory (created).
        result: The arm's run.
        tariff_scenario: The tariff scenario the run used.
        scored_start: First quarter of the scoring window.
        scored_end: End of the scoring window (exclusive).

    Returns:
        The summary.
    """
    directory.mkdir(parents=True, exist_ok=True)
    with (directory / "quarters.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["ts", "segment", "scored", "provenance", "band_low_c", "band_high_c", "source", "battery_kw",
                         "commanded", "planned_temp_c", "planned_heat_kwh", "solve_seconds",
                         "import_kwh", "export_kwh", "import_price", "export_price", "cost_eur", "soc_kwh",
                         "charge_kw", "discharge_kw", "base_kw", "ev_kw", "pv_kw", "t_top_c", "flags",
                         *_TOTAL_FIELDS])
        for q in result.quarters:
            s = q.settlement
            writer.writerow([q.ts.isoformat(), q.segment, int(q.scored), q.provenance, q.step.band_low_c,
                             q.step.band_high_c, q.step.source, q.step.battery_kw, int(q.step.commanded),
                             "" if q.step.planned_temp_c is None else q.step.planned_temp_c,
                             "" if q.step.planned_heat_kwh is None else q.step.planned_heat_kwh,
                             "" if q.solve_seconds is None else q.solve_seconds, s.import_kwh, s.export_kwh,
                             s.import_price, s.export_price, s.cost_eur, q.soc_kwh, q.charge_kw, q.discharge_kw,
                             q.base_kw, q.ev_kw, q.pv_kw, q.t_top_c, ";".join(q.flags),
                             *(getattr(q.totals, name) for name in _TOTAL_FIELDS)])
    with (directory / "starts.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["ts", "source", "scored"])
        writer.writerows([(ts.isoformat(), source, int(scored)) for ts, source, scored in result.starts])
    (directory / "solves.json").write_text(json.dumps(result.solves, indent=1, allow_nan=False, default=str) + "\n")
    summary = summarize(result, tariff_scenario, scored_start, scored_end)
    (directory / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
    return summary
