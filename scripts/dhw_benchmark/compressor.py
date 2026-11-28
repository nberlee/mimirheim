"""The compressor electric power model for simulated runs (ticket 04, step 4a; plan R3, R4, S2).

Calibration fits the heat a measured compressor power delivers; a
simulated run that never happened also needs that power. It is modelled as
a linear function of the reconstructed coil-node temperatures and the
source temperature, in kW:

- ``first``: ``a + b (T_first - 45) + d (source - 10)``;
- ``both``: ``a + b (T_first - 45) + c (T_second - 45) + d (source - 10)``,

where ``T_first`` and ``T_second`` are the nodes the coil circuit reaches
first and second (the coil order of the scenario), at the minute's start.

Samples are the coil-active minutes with positive compressor power (after
auxiliary power) of the accepted heating windows, with node states from the
draw trace. Validation is leave-one-ISO-week-out with the plant fixed
(it is the benchmark's single installation model, spec §17): per fold the
coefficients, the clipping ranges and the auxiliary power come from the
other weeks only (windows touching the held-out week or its windows are
excluded, as in ``calib_cv.fold_plan``). It is one-step: predictions on
states reconstructed with the recorded power, compared per run with the
recorded compressor electricity; it does not measure forward-simulation
drift. The set with the lower held-out per-run MAE is used (a tie within
1e-9 relative goes to ``first``); a relative MAE above 15 % of mean run
electricity marks the model strained (reported, not blocking). The final
model is refitted on all samples.

In simulation, regressors outside their fitted range are clamped to it,
the output is clamped to the observed power range, and clamped minutes are
counted by the caller.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import Any, Literal

import numpy as np

from dhw_benchmark.calib_cv import fold_aux, fold_plan
from dhw_benchmark.calib_heat import A_LOW, B_LOW, compressor_electric_kw
from dhw_benchmark.draws import DrawTrace
from dhw_benchmark.inputs import TankRow
from dhw_benchmark.model import CalibratedModel

Regressors = Literal["first", "both"]

STRAINED_RELATIVE_MAE = 0.15
SOURCE_REF_C = 10.0
NODE_REF_C = 45.0
_TIE = 1e-9
_MINUTE = timedelta(minutes=1)


@dataclass(frozen=True)
class PowerSample:
    """One coil-active minute.

    Attributes:
        ts: Minute start.
        t_first: Temperature of the first coil node at the minute's start.
        t_second: Temperature of the second coil node.
        source: Source temperature.
        power_kw: Compressor electricity (after auxiliary power).
    """

    ts: datetime
    t_first: float
    t_second: float
    source: float
    power_kw: float


@dataclass(frozen=True)
class PowerModel:
    """A fitted power model.

    Attributes:
        regressors: ``first`` or ``both``.
        coef: ``(a, b, d)`` or ``(a, b, c, d)``.
        ranges: Fitted range per regressor (``t_first``, ``t_second``, ``source``).
        power_range_kw: Observed compressor power range.
    """

    regressors: Regressors
    coef: tuple[float, ...]
    ranges: dict[str, tuple[float, float]]
    power_range_kw: tuple[float, float]

    def predict(self, t_first: float, t_second: float, source: float) -> tuple[float, bool]:
        """Compressor electricity for a minute.

        Args:
            t_first: First coil node temperature.
            t_second: Second coil node temperature.
            source: Source temperature.

        Returns:
            ``(kW, clamped)``: clamped when a regressor or the output left
            its fitted range.
        """
        values = {"t_first": t_first, "t_second": t_second, "source": source}
        clamped = False
        for name, (low, high) in self.ranges.items():
            inside = min(high, max(low, values[name]))
            clamped |= inside != values[name]
            values[name] = inside
        p = float(np.dot(self.coef, _features(values["t_first"], values["t_second"], values["source"], self.regressors)))
        low, high = self.power_range_kw
        out = min(high, max(low, p))
        return out, clamped or out != p

    def to_dict(self) -> dict[str, Any]:
        """A JSON-ready form."""
        return {
            "regressors": self.regressors,
            "coef": list(self.coef),
            "ranges": {k: list(v) for k, v in self.ranges.items()},
            "power_range_kw": list(self.power_range_kw),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> PowerModel:
        """The model from ``to_dict`` output.

        Args:
            data: The stored form.

        Returns:
            The model.
        """
        return cls(
            regressors=data["regressors"],
            coef=tuple(data["coef"]),
            ranges={k: (v[0], v[1]) for k, v in data["ranges"].items()},
            power_range_kw=(data["power_range_kw"][0], data["power_range_kw"][1]),
        )


def _features(t_first: float, t_second: float, source: float, regressors: Regressors) -> list[float]:
    if regressors == "first":
        return [1.0, t_first - NODE_REF_C, source - SOURCE_REF_C]
    return [1.0, t_first - NODE_REF_C, t_second - NODE_REF_C, source - SOURCE_REF_C]


def window_samples(
    window: Sequence[TankRow], trace: DrawTrace, model: CalibratedModel, aux_kw: float
) -> list[PowerSample]:
    """Coil-active minutes of one window with their reconstructed coil-node states.

    Args:
        window: An accepted heating window.
        trace: The draw trace (minute states).
        model: The scenario's model (coil order).
        aux_kw: Auxiliary power to subtract.

    Returns:
        The samples; minutes without a state or a source reading are skipped.
    """
    first, second = (A_LOW, B_LOW) if model.settings.coil_order == "A" else (B_LOW, A_LOW)
    out = []
    for row in window:
        power = compressor_electric_kw(row, aux_kw)
        state = trace.minute_states.get(row.ts)
        if not isinstance(power, float) or power <= 0.0 or state is None or row.brine_in_c is None:
            continue
        out.append(PowerSample(row.ts, state[first], state[second], row.brine_in_c, power))
    return out


def fit_power(samples: Sequence[PowerSample], regressors: Regressors) -> PowerModel:
    """Least-squares fit of one regressor set.

    Args:
        samples: Training samples.
        regressors: Which set.

    Returns:
        The model with its fitted ranges.

    Raises:
        ValueError: Without samples.
    """
    if not samples:
        raise ValueError("no compressor samples to fit")
    x = np.asarray([_features(s.t_first, s.t_second, s.source, regressors) for s in samples])
    y = np.asarray([s.power_kw for s in samples])
    coef, *_ = np.linalg.lstsq(x, y, rcond=None)
    def rng(values: list[float]) -> tuple[float, float]:
        return (min(values), max(values))

    ranges = {"t_first": rng([s.t_first for s in samples]), "source": rng([s.source for s in samples])}
    if regressors == "both":
        ranges["t_second"] = rng([s.t_second for s in samples])
    return PowerModel(regressors, tuple(float(c) for c in coef), ranges, rng([s.power_kw for s in samples]))


def _unique(samples: Sequence[PowerSample]) -> list[PowerSample]:
    """One sample per minute, in time order (padded windows can overlap)."""
    return sorted({s.ts: s for s in samples}.values(), key=lambda s: s.ts)


def _runs(samples: Sequence[PowerSample]) -> list[list[PowerSample]]:
    """Consecutive minutes form one run."""
    runs: list[list[PowerSample]] = []
    for s in samples:
        if runs and s.ts - runs[-1][-1].ts == _MINUTE:
            runs[-1].append(s)
        else:
            runs.append([s])
    return runs


def build_power_model(
    rows: Sequence[TankRow],
    heating: Sequence[Sequence[TankRow]],
    trace: DrawTrace,
    model: CalibratedModel,
) -> tuple[PowerModel, dict[str, Any]]:
    """Choose, validate and fit the power model.

    Args:
        rows: All minute rows (auxiliary power per fold).
        heating: Accepted heating windows.
        trace: The draw trace (minute states).
        model: The scenario's model.

    Returns:
        The final model (all samples, the calibrated auxiliary power) and a
        report: held-out per-run MAE per regressor set, the choice, whether
        validation was available, the strained flag (None when no fold
        could be evaluated) and the final coefficients.
    """
    errors: dict[str, list[float]] = {"first": [], "both": []}
    actual_runs: list[float] = []
    for fold in fold_plan(heating, []):
        aux, _ = fold_aux(fold, rows)
        train = _unique([s for w in fold.train_heating for s in window_samples(w, trace, model, aux)])
        test = _unique([s for w in fold.test_heating for s in window_samples(w, trace, model, aux)])
        if not train or not test:
            continue
        fitted = {kind: fit_power(train, kind) for kind in ("first", "both")}
        for run in _runs(test):
            actual = sum(s.power_kw for s in run) / 60.0
            actual_runs.append(actual)
            for kind, m in fitted.items():
                predicted = sum(m.predict(s.t_first, s.t_second, s.source)[0] for s in run) / 60.0
                errors[kind].append(abs(predicted - actual))
    mean_run = float(np.mean(actual_runs)) if actual_runs else float("nan")
    held_out = {
        kind: {
            "runs": len(errs),
            "mae_kwh": float(np.mean(errs)) if errs else None,
            "relative_mae": float(np.mean(errs)) / mean_run if errs and mean_run > 0 else None,
        }
        for kind, errs in errors.items()
    }
    first_mae, both_mae = held_out["first"]["mae_kwh"], held_out["both"]["mae_kwh"]
    chosen: Regressors = "first"
    if first_mae is not None and both_mae is not None and both_mae < first_mae * (1.0 - _TIE):
        chosen = "both"
    relative = held_out[chosen]["relative_mae"]
    # The final fit subtracts the calibrated auxiliary power, the same value
    # the simulation adds back (plan R1), so the decomposition is consistent.
    aux = model.settings.aux_kw
    final = fit_power(_unique([s for w in heating for s in window_samples(w, trace, model, aux)]), chosen)
    report = {
        "regressors": chosen,
        "held_out": held_out,
        "mean_run_kwh": mean_run if actual_runs else None,
        "validation_available": relative is not None,
        "strained": None if relative is None else relative > STRAINED_RELATIVE_MAE,
        "validation": "one-step on reconstructed states, leave-one-ISO-week-out (plan revision 3, S2)",
        "model": final.to_dict(),
    }
    return final, report
