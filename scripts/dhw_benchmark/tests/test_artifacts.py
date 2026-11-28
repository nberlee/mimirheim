"""Unit tests for scripts/dhw_benchmark/artifacts.py: cached draw trace and power model."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest

from dhw_benchmark import artifacts
from dhw_benchmark.artifacts import Scenario, build_artifacts, cache_key
from dhw_benchmark.compressor import PowerModel
from dhw_benchmark.draws import DrawQuarter, DrawTrace

T0 = datetime(2026, 11, 2, 0, 0, tzinfo=UTC)


def _fake(monkeypatch: pytest.MonkeyPatch, calls: list[str]) -> None:
    """Replace the expensive steps by counters returning fixed results."""
    trace = DrawTrace(quarters=[DrawQuarter(T0, 0.5, True, 0.1, 0.02, -0.01),
                                DrawQuarter(T0 + timedelta(minutes=15), None, False, None)], bound_clamps=3)
    power = PowerModel("first", (1.4, 0.02, 0.03), {"t_first": (20.0, 50.0), "source": (8.0, 13.0)}, (1.0, 2.0))
    monkeypatch.setattr(artifacts, "_inputs", lambda config, scenario: ([], [], None))
    monkeypatch.setattr(artifacts, "reconstruct_trace", lambda rows, model: calls.append("trace") or trace)
    monkeypatch.setattr(artifacts, "build_power_model",
                        lambda rows, heating, trace, model: calls.append("power") or (power, {"regressors": "first"}))


class _Config:
    def __init__(self, tmp_path: Path) -> None:
        self.cache_dir = tmp_path / "cache"
        self.data_dir = tmp_path
        self.calibration = tmp_path / "calibration.json"
        (tmp_path / "tank.csv").write_text("ts\n")
        self.calibration.write_text("{}")


def test_a_second_build_with_the_same_inputs_reads_the_cache(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The artifacts are computed once and read back identically."""
    calls: list[str] = []
    _fake(monkeypatch, calls)
    config = _Config(tmp_path)
    first = build_artifacts(config, Scenario())  # type: ignore[arg-type]
    second = build_artifacts(config, Scenario())  # type: ignore[arg-type]
    assert calls == ["trace", "power"]
    assert [q.draw_kwh for q in second.draws] == [0.5, None]
    assert second.power == first.power and second.key == first.key
    assert second.covered == (T0, T0 + timedelta(minutes=15))
    assert second.bound_clamps == 3
    assert (second.draws[0].correction_a_kwh, second.draws[0].correction_b_kwh) == (0.02, -0.01)


def test_changed_inputs_or_scenario_recompute(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A changed input file, calibration or scenario setting changes the key."""
    calls: list[str] = []
    _fake(monkeypatch, calls)
    config = _Config(tmp_path)
    base = cache_key(config, Scenario())  # type: ignore[arg-type]
    assert cache_key(config, Scenario(coil_order="A")) != base  # type: ignore[arg-type]
    assert cache_key(config, Scenario(cold_temp_c=16.0)) != base  # type: ignore[arg-type]
    build_artifacts(config, Scenario())  # type: ignore[arg-type]
    (tmp_path / "tank.csv").write_text("ts\nchanged\n")
    assert cache_key(config, Scenario()) != base  # type: ignore[arg-type]
    build_artifacts(config, Scenario())  # type: ignore[arg-type]
    assert calls == ["trace", "power", "trace", "power"]


def test_a_truncated_cache_entry_is_rebuilt(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """S5: a draws.csv that no longer spans its recorded interval is not reused."""
    calls: list[str] = []
    _fake(monkeypatch, calls)
    config = _Config(tmp_path)
    art = build_artifacts(config, Scenario())  # type: ignore[arg-type]
    draws_csv = config.cache_dir / art.key[:16] / "draws.csv"
    lines = draws_csv.read_text().splitlines()
    draws_csv.write_text("\n".join(lines[:-1]) + "\n")
    build_artifacts(config, Scenario())  # type: ignore[arg-type]
    assert calls == ["trace", "power", "trace", "power"]


def test_the_draw_rule_defaults_to_the_calibrated_one(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Without an override the heating windows use calibration.json's draw rule."""
    import json

    from dhw_benchmark.calib_windows import DrawRule

    config = _Config(tmp_path)
    config.calibration.write_text(json.dumps({"settings": {"draw_rule": {"lower_fall_k": 0.25, "top_fall_k": 0.15,
                                                                          "window_minutes": 15}}}))
    seen = []
    monkeypatch.setattr(artifacts, "read_rows", lambda path, model: [])
    monkeypatch.setattr(artifacts, "heating_windows", lambda rows, rule: seen.append(rule) or type("R", (), {"accepted": []})())
    monkeypatch.setattr(artifacts, "load_model", lambda *a: None)
    artifacts._inputs(config, Scenario())  # type: ignore[arg-type]
    artifacts._inputs(config, Scenario(draw_rule=DrawRule()))  # type: ignore[arg-type]
    assert seen == [DrawRule(0.25, 0.15, 15), DrawRule()]
