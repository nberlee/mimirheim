"""Cached per-scenario artifacts: the draw trace and the compressor power model (ticket 04, plan S5).

Reconstructing the draws over the whole history takes minutes, so the
result is cached per scenario. A cache entry is keyed by the SHA-256 of the
inputs it reads (``tank.csv`` and ``calibration.json``), the scenario
settings (coil order, cold-water temperature, draw rule) and the source of
the harness modules that produce it; the key and the covered interval are
stored with the artifact, and any mismatch recomputes. Nothing is reused
silently after a data correction or a code change.

This module caches; the computations live in ``draws`` and ``compressor``.
"""

from __future__ import annotations

import csv
import hashlib
import inspect
import json
import sys
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Protocol

from dhw_benchmark import calib_cv, calib_fit, calib_heat, calib_windows, compressor, draws, inputs, model, plant
from dhw_benchmark.calib_heat import CoilOrder
from dhw_benchmark.calib_windows import DrawRule, heating_windows
from dhw_benchmark.compressor import PowerModel, build_power_model
from dhw_benchmark.draws import QUARTER, DrawQuarter, reconstruct_trace
from dhw_benchmark.inputs import TankRow, read_rows
from dhw_benchmark.model import CalibratedModel, load_model

_MODULES = (plant, calib_heat, calib_fit, calib_cv, calib_windows, inputs, draws, compressor, model)


class _Paths(Protocol):
    """The part of the harness configuration this module reads."""

    cache_dir: Path
    data_dir: Path
    calibration: Path


@dataclass(frozen=True)
class Scenario:
    """The settings that change the artifacts (plan R11).

    Attributes:
        coil_order: Coil order, or None for the central one.
        cold_temp_c: Cold-water override, or None for the calibrated value.
        draw_rule: Draw suspicion thresholds for the heating windows, or
            None for the rule recorded in ``calibration.json`` (an explicit
            rule is a scenario override).
    """

    coil_order: CoilOrder | None = None
    cold_temp_c: float | None = None
    draw_rule: DrawRule | None = None


@dataclass(frozen=True)
class Artifacts:
    """The cached artifacts of one scenario.

    Attributes:
        key: The cache key.
        draws: The draw trace per quarter.
        power: The compressor power model.
        power_report: Its validation report.
        covered: First and last quarter start of the trace.
        bound_clamps: Hidden-node shifts clamped by anchoring (S8).
    """

    key: str
    draws: list[DrawQuarter]
    power: PowerModel
    power_report: dict[str, Any]
    covered: tuple[datetime, datetime] | None
    bound_clamps: int = 0


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def cache_key(config: _Paths, scenario: Scenario) -> str:
    """The cache key of a scenario's artifacts.

    Args:
        config: Input and calibration paths.
        scenario: The scenario.

    Returns:
        A hex SHA-256 over the inputs, the settings and the module sources.
    """
    parts = {
        "tank": _sha(config.data_dir / "tank.csv"),
        "calibration": _sha(config.calibration),
        "scenario": {"coil_order": scenario.coil_order, "cold_temp_c": scenario.cold_temp_c,
                     "draw_rule": None if scenario.draw_rule is None else asdict(scenario.draw_rule)},
        "modules": [
            hashlib.sha256(inspect.getsource(m).encode()).hexdigest() for m in (*_MODULES, sys.modules[__name__])
        ],
    }
    return hashlib.sha256(json.dumps(parts, sort_keys=True).encode()).hexdigest()


def _inputs(config: _Paths, scenario: Scenario) -> tuple[list[TankRow], list[list[TankRow]], CalibratedModel]:
    """Minute rows, accepted heating windows and the scenario's model."""
    rows = read_rows(config.data_dir / "tank.csv", TankRow)
    rule = scenario.draw_rule
    if rule is None:
        rule = DrawRule(**json.loads(config.calibration.read_text())["settings"]["draw_rule"])
    heating = heating_windows(rows, rule).accepted
    return rows, heating, load_model(config.calibration, scenario.coil_order, scenario.cold_temp_c)


def _write(directory: Path, art: Artifacts) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    with (directory / "draws.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["ts", "draw_kwh", "fitted", "residual_k", "correction_a_kwh", "correction_b_kwh"])
        for q in art.draws:
            writer.writerow([q.ts.isoformat(), "" if q.draw_kwh is None else repr(q.draw_kwh), int(q.fitted),
                             "" if q.residual_k is None else repr(q.residual_k), repr(q.correction_a_kwh),
                             repr(q.correction_b_kwh)])
    meta = {
        "key": art.key,
        "covered": [art.covered[0].isoformat(), art.covered[1].isoformat()] if art.covered else None,
        "power": art.power.to_dict(),
        "power_report": art.power_report,
        "bound_clamps": art.bound_clamps,
    }
    (directory / "meta.json").write_text(json.dumps(meta, indent=2, allow_nan=False))


def _read(directory: Path, key: str) -> Artifacts | None:
    meta_path = directory / "meta.json"
    if not meta_path.exists():
        return None
    meta = json.loads(meta_path.read_text())
    if meta.get("key") != key:
        return None
    with (directory / "draws.csv").open() as f:
        quarters = [
            DrawQuarter(
                ts=datetime.fromisoformat(r["ts"]),
                draw_kwh=float(r["draw_kwh"]) if r["draw_kwh"] else None,
                fitted=r["fitted"] == "1",
                residual_k=float(r["residual_k"]) if r["residual_k"] else None,
                correction_a_kwh=float(r["correction_a_kwh"]),
                correction_b_kwh=float(r["correction_b_kwh"]),
            )
            for r in csv.DictReader(f)
        ]
    covered = tuple(datetime.fromisoformat(v) for v in meta["covered"]) if meta["covered"] else None
    if not _consistent(quarters, covered):
        return None  # a damaged or truncated entry is rebuilt
    return Artifacts(
        key, quarters, PowerModel.from_dict(meta["power"]), meta["power_report"], covered, meta["bound_clamps"]  # type: ignore[arg-type]
    )


def _consistent(quarters: list[DrawQuarter], covered: tuple[datetime, ...] | None) -> bool:
    """The stored trace spans exactly its recorded interval, one quarter apart."""
    if covered is None:
        return not quarters
    if not quarters or (quarters[0].ts, quarters[-1].ts) != covered:
        return False
    return all(b.ts - a.ts == QUARTER for a, b in zip(quarters, quarters[1:], strict=False))


def build_artifacts(config: _Paths, scenario: Scenario) -> Artifacts:
    """The scenario's draw trace and power model, from the cache when current.

    Args:
        config: Input, calibration and cache paths.
        scenario: The scenario.

    Returns:
        The artifacts.
    """
    key = cache_key(config, scenario)
    directory = config.cache_dir / key[:16]
    cached = _read(directory, key)
    if cached is not None:
        return cached
    rows, heating, scenario_model = _inputs(config, scenario)
    trace = reconstruct_trace(rows, scenario_model)
    power, report = build_power_model(rows, heating, trace, scenario_model)
    covered = (trace.quarters[0].ts, trace.quarters[-1].ts) if trace.quarters else None
    art = Artifacts(key, trace.quarters, power, report, covered, trace.bound_clamps)
    _write(directory, art)
    return art
