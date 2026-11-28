"""The draw trace: hot water demand reconstructed from the recorded history (ticket 04, step 4a).

The calibrated four-node plant runs forward over the minute data with the
recorded heat input, and per quarter the draw heat that best explains both
probes at the quarter's end is chosen (``plant.reconstruct_draws``, spec
§14.1). The reconstruction runs in stretches: a quarter is fitted only when
all its minutes exist, every minute's heat input is valid for
reconstruction (a known mode, and the checks of
``calib_heat.heat_input_valid``: a minute of unknown mode may have heated)
and both probes exist at the quarter's end. Any other quarter has no draw
(the simulation fills it from the draw forecaster, flagged; plan revision
3, S3), and the next stretch starts from the probes at the first later
quarter start where both exist (hidden nodes per plan amendment AA).

Within a stretch each quarter starts from the previous quarter's end state,
anchored to the probes when the model deviates from either probe by more
than 0.3 K (plan revision 3, S7 and S8): the observed nodes take the
measured values and each tank's hidden node moves by the same amount as
that tank's observed node (kept within the cold-water temperature and
99 C), which keeps the modelled stratification. Without anchoring the model
drifts over days, and a draw can only cool, so a model running cold would
hide draws; the deadband keeps probe noise from creating draws. The heat
each anchoring adds or removes is recorded.

The state at the start of every minute of a fitted quarter is kept: the
compressor power model is fitted on those states.

This module reconstructs; it does not forecast or simulate arms.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from datetime import datetime, timedelta

from dhw_benchmark.calib_fit import initial_state
from dhw_benchmark.calib_heat import A_HIGH, A_LOW, B_HIGH, B_LOW, HeatInput, heat_input, heat_input_valid
from dhw_benchmark.inputs import TankRow
from dhw_benchmark.model import CalibratedModel
from dhw_benchmark.plant import KWH_PER_LITRE_KELVIN, PlantState, reconstruct_draws, step_minute

QUARTER = timedelta(minutes=15)
_MINUTE = timedelta(minutes=1)


@dataclass(frozen=True)
class DrawQuarter:
    """One quarter of the trace.

    Attributes:
        ts: Quarter start.
        draw_kwh: Draw heat (kWh at 40 C), or None when not reconstructed.
        fitted: Whether the draw was fitted to the probes.
        residual_k: Root-mean-square probe error at the quarter's end, or None.
        correction_a_kwh: Heat added to tank A by anchoring at the quarter's
            start (signed), 0 when not anchored.
        correction_b_kwh: The same for tank B.
    """

    ts: datetime
    draw_kwh: float | None
    fitted: bool
    residual_k: float | None
    correction_a_kwh: float = 0.0
    correction_b_kwh: float = 0.0


@dataclass
class DrawTrace:
    """The draw trace over the history.

    Attributes:
        quarters: Every quarter from the first to the last data quarter.
        minute_states: Node temperatures at the start of each minute of a
            fitted quarter.
        bound_clamps: Hidden-node shifts clamped to the physical bounds.
    """

    quarters: list[DrawQuarter] = field(default_factory=list)
    minute_states: dict[datetime, list[float]] = field(default_factory=dict)
    bound_clamps: int = 0


def _valid_for_reconstruction(row: TankRow, aux_kw: float) -> bool:
    """A known mode and a determinable heat input."""
    return row.mode is not None and heat_input_valid(row, aux_kw)


ANCHOR_DEADBAND_K = 0.3
MAX_TEMP_C = 99.0


@dataclass(frozen=True)
class Anchoring:
    """The result of anchoring one quarter start.

    Attributes:
        state: The state to continue from.
        correction_a_kwh: Heat added to tank A (signed) by the shift.
        correction_b_kwh: Heat added to tank B (signed).
        clamps: Hidden nodes clamped to the bounds.
    """

    state: PlantState
    correction_a_kwh: float
    correction_b_kwh: float
    clamps: int


def anchor(
    state: PlantState, row: TankRow, lower_node: int, capacity_kwh_per_k: list[float], cold_temp_c: float
) -> Anchoring:
    """Shift a model state to the probes when it deviates by more than the deadband (S7, S8).

    The observed nodes take the measured values; each tank's hidden node
    moves by the same amount as that tank's observed node, kept within the
    cold-water temperature and 99 C.

    Args:
        state: Model state at a quarter start.
        row: The minute with both probe readings.
        lower_node: Node the lower probe observes (A_LOW or A_HIGH).
        capacity_kwh_per_k: Heat capacity per node.
        cold_temp_c: Lower bound for a shifted hidden node.

    Returns:
        The anchoring.
    """
    assert row.t_lower_c is not None and row.t_top_c is not None
    temps = list(state.temps_c)
    d_a = row.t_lower_c - temps[lower_node]
    d_b = row.t_top_c - temps[B_HIGH]
    if max(abs(d_a), abs(d_b)) <= ANCHOR_DEADBAND_K:
        return Anchoring(state, 0.0, 0.0, 0)
    new = list(temps)
    hidden_a = A_HIGH if lower_node == A_LOW else A_LOW
    new[lower_node] = row.t_lower_c
    new[B_HIGH] = row.t_top_c
    clamps = 0
    for node, shift in ((hidden_a, d_a), (B_LOW, d_b)):
        value = temps[node] + shift
        bounded = min(MAX_TEMP_C, max(cold_temp_c, value))
        clamps += bounded != value
        new[node] = bounded
    delta = [c * (n - o) for c, n, o in zip(capacity_kwh_per_k, new, temps, strict=True)]
    return Anchoring(PlantState(temps_c=new), delta[A_LOW] + delta[A_HIGH], delta[B_LOW] + delta[B_HIGH], clamps)


def _floor_quarter(ts: datetime) -> datetime:
    return ts - timedelta(minutes=ts.minute % 15, seconds=ts.second, microseconds=ts.microsecond)


def reconstruct_trace(rows: Sequence[TankRow], model: CalibratedModel) -> DrawTrace:
    """Reconstruct the draw trace over minute rows.

    Args:
        rows: Minute rows in time order.
        model: The calibrated model of the scenario.

    Returns:
        The trace.
    """
    by_ts = {r.ts: r for r in rows}
    settings = model.settings
    plant = model.params.plant(settings)
    cop, law = model.params.cop(), model.params.law(settings)
    trace = DrawTrace()
    if not rows:
        return trace
    start = _floor_quarter(rows[0].ts)
    end = _floor_quarter(rows[-1].ts)

    def quarter_ok(ts: datetime) -> bool:
        minutes = [by_ts.get(ts + k * _MINUTE) for k in range(15)]
        closing = by_ts.get(ts + QUARTER)
        return (
            all(m is not None and _valid_for_reconstruction(m, settings.aux_kw) for m in minutes)
            and closing is not None
            and closing.t_lower_c is not None
            and closing.t_top_c is not None
        )

    def startable(ts: datetime) -> bool:
        row = by_ts.get(ts)
        return row is not None and row.t_lower_c is not None and row.t_top_c is not None

    ts = start
    while ts <= end:
        if not (startable(ts) and quarter_ok(ts)):
            trace.quarters.append(DrawQuarter(ts=ts, draw_kwh=None, fitted=False, residual_k=None))
            ts += QUARTER
            continue
        stretch = [ts]
        while stretch[-1] + QUARTER <= end and quarter_ok(stretch[-1] + QUARTER):
            stretch.append(stretch[-1] + QUARTER)
        minutes = [by_ts[q + k * _MINUTE] for q in stretch for k in range(15)]

        def provider(i: int, state: PlantState, minutes: list[TankRow] = minutes) -> HeatInput:
            heat = heat_input(minutes[i], settings.aux_kw, state.temps_c, cop, law, model.domain)
            assert isinstance(heat, HeatInput)  # validated by quarter_ok
            return heat

        state = initial_state(by_ts[ts], settings)
        capacity = [v * KWH_PER_LITRE_KELVIN for v in plant.volumes_l]
        for k, q in enumerate(stretch):
            corr_a = corr_b = 0.0
            if k > 0:
                anchoring = anchor(state, by_ts[q], settings.lower_node, capacity, plant.cold_temp_c)
                state, corr_a, corr_b = anchoring.state, anchoring.correction_a_kwh, anchoring.correction_b_kwh
                trace.bound_clamps += anchoring.clamps

            def quarter_heat(i: int, st: PlantState, k: int = k) -> HeatInput:
                return provider(15 * k + i, st)

            closing = by_ts[q + QUARTER]
            result = reconstruct_draws(
                plant, state, quarter_heat, [(closing.t_lower_c, closing.t_top_c)], settings.lower_node, B_HIGH
            )
            draw = result.draws_kwh[0]
            for m in range(15):
                trace.minute_states[q + m * _MINUTE] = list(state.temps_c)
                state, _ = step_minute(plant, state, quarter_heat(m, state), draw / 15)
            trace.quarters.append(
                DrawQuarter(
                    ts=q,
                    draw_kwh=draw,
                    fitted=True,
                    residual_k=result.residual_k[0],
                    correction_a_kwh=corr_a,
                    correction_b_kwh=corr_b,
                )
            )
        ts = stretch[-1] + QUARTER
    return trace
