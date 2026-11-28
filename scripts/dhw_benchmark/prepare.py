"""Build a run's inputs from the input set and the cached artifacts (ticket 04, step 4e).

One scenario's ``SimInputs``: retail prices for the tariff scenario (spec
§22), the recorded household quarters, the minute data, the draw trace of
the scenario's artifacts, the PV forecast (archive, irradiance fallback
fitted on the calibration weeks, scaled for the PV sensitivity), the
recorded "other electricity" (plan R8: base load + EV + replayed heat-pump
electricity, i.e. the recorded power in space heating and legionella
minutes and the calibrated aux otherwise), the source-temperature medians
(amendment I) and the scored period (spec §9).

This module prepares data; it does not simulate.
"""

from __future__ import annotations

import csv
from datetime import UTC, date, datetime, time, timedelta

from dhw_benchmark.artifacts import Artifacts
from dhw_benchmark.forecasts import LOCAL
from dhw_benchmark.harness import HarnessConfig, Tariff, TariffScenario
from dhw_benchmark.inputs import ActualsRow, PriceRow, TankRow, WeatherRow, read_rows
from dhw_benchmark.loop import QUARTER, SimInputs, replayed_hp_kw, source_medians
from dhw_benchmark.model import CalibratedModel
from dhw_benchmark.pv_forecast import fit_irradiance_model, pv_series


def _local_midnight(day: date) -> datetime:
    return datetime.combine(day, time(0), tzinfo=LOCAL).astimezone(UTC)


def other_electricity(
    actuals: dict[datetime, ActualsRow], tank: dict[datetime, TankRow], aux_kw: float
) -> dict[datetime, float]:
    """Recorded other electricity per quarter (plan R8).

    Args:
        actuals: Recorded household quarters.
        tank: Recorded minutes.
        aux_kw: Calibrated auxiliary power.

    Returns:
        Base load + EV + the heat-pump power execution replays
        (``loop.replayed_hp_kw``) per quarter with complete actuals.
    """
    return {
        ts: a.base_load_kw + a.ev_kw + replayed_hp_kw(tank, ts, aux_kw)
        for ts, a in actuals.items()
        if a.base_load_kw is not None and a.ev_kw is not None
    }


def prepare_inputs(
    config: HarnessConfig,
    tariff: Tariff,
    artifacts: Artifacts,
    model: CalibratedModel,
    tariff_scenario: TariffScenario = "2027",
    pv_scale: float = 1.0,
) -> tuple[SimInputs, dict[str, int]]:
    """Prepare one scenario's inputs.

    Args:
        config: The harness configuration.
        tariff: Retail formulas.
        artifacts: The scenario's draw trace and power model.
        model: The scenario's calibrated model.
        tariff_scenario: ``2027`` (main) or ``current``.
        pv_scale: PV forecast scale (1.0, or 0.8 / 1.2 for the sensitivity).

    Returns:
        The inputs and counts of PV forecast sources.
    """
    data = config.data_dir
    spot = [(r.ts, r.spot_eur_per_kwh) for r in read_rows(data / "prices.csv", PriceRow) if r.spot_eur_per_kwh is not None]
    prices = tariff.retail(spot, tariff_scenario)
    actuals = {r.ts: r for r in read_rows(data / "actuals.csv", ActualsRow)}
    rows = read_rows(data / "tank.csv", TankRow)
    tank = {r.ts: r for r in rows}
    weather = {r.ts: r.gti_w_m2 for r in read_rows(data / "weather.csv", WeatherRow) if r.gti_w_m2 is not None}
    archive: dict[datetime, float] = {}
    cache = config.cache_dir / "pv_forecast.csv"
    if cache.exists():
        with cache.open() as f:
            archive = {datetime.fromisoformat(r["ts"]): float(r["pv_kw"]) for r in csv.DictReader(f)}
    cal_start = _local_midnight(config.periods.calibration_start)
    cal_end = _local_midnight(config.periods.calibration_end + timedelta(days=1))
    recorded_pv = {ts: a.pv_kw for ts, a in actuals.items() if a.pv_kw is not None and cal_start <= ts < cal_end}
    slope = fit_irradiance_model(recorded_pv, weather)
    first = min([*actuals, *(ts for ts in tank if ts.minute % 15 == 0 and ts.second == 0)])
    last = max([*actuals, *(ts for ts in tank if ts.minute % 15 == 0 and ts.second == 0)])
    quarters = []
    ts = first
    while ts <= last:
        quarters.append(ts)
        ts += QUARTER
    pv = pv_series(archive, weather, slope, quarters)
    sources = {"archive": 0, "irradiance": 0, "missing": 0}
    for _, src in pv.values():
        sources[src] += 1
    weekly, overall = source_medians(rows)
    scored_start = _local_midnight(config.periods.warmup_end + timedelta(days=1))
    if config.periods.scored_end is not None:
        scored_end = _local_midnight(config.periods.scored_end + timedelta(days=1))
    else:  # the last full local day of data (spec §9)
        scored_end = _local_midnight((last + QUARTER).astimezone(LOCAL).date())
    inputs = SimInputs(
        quarters=quarters,
        prices=prices,
        actuals=actuals,
        tank=tank,
        draws={q.ts: q.draw_kwh for q in artifacts.draws},
        pv_forecast={ts: kw * pv_scale for ts, (kw, _) in pv.items()},
        other_kw=other_electricity(actuals, tank, model.settings.aux_kw),
        weekly_source_c=weekly,
        overall_source_c=overall,
        scored_start=scored_start,
        scored_end=scored_end,
    )
    return inputs, sources
