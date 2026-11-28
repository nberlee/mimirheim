"""The benchmark harness configuration and the installation values it reads (ticket 04, step 4a).

The harness has its own schema (spec §10): periods, the appliance and
comfort settings, and the paths of the installation's own configuration
files. Battery and grid values are read from the user's mimirheim
configuration with mimirheim's own schema, and retail prices from the price
helper's configuration with that helper's own formula compiler and hourly
aggregation, so the benchmark prices and stores energy exactly as
production does. Values stay in those private files; the harness config
holds only their paths.

This module loads and evaluates configuration; it does not simulate.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from typing import Literal
from zoneinfo import ZoneInfo

import yaml
from pydantic import BaseModel, ConfigDict, Field, model_validator

from mimirheim.config.schema import load_config
from nordpool.config import NordpoolApiConfig, _compile_formula
from nordpool.fetcher import _INTERVAL_MINUTES, _aggregate_to_interval

NET_METERING_END = datetime(2027, 1, 1, tzinfo=ZoneInfo("Europe/Amsterdam")).astimezone(UTC)
"""Net metering ends at local midnight of 2027-01-01 (spec §1: local calendar days)."""

TariffScenario = Literal["2027", "current"]
"""Which export formula applies (spec §22): the 2027 tariff is the main scenario."""


class Periods(BaseModel):
    """The chronological split of spec §9 (forecasters, B0's band, B1's N).

    Attributes:
        calibration_start: First day of the calibration weeks.
        calibration_end: Last day of the calibration weeks.
        warmup_end: Last day of the warm-up (not scored).
        scored_end: Last scored day, or None for the last full data day.
    """

    model_config = ConfigDict(extra="forbid")

    calibration_start: date
    calibration_end: date
    warmup_end: date
    scored_end: date | None = None

    @model_validator(mode="after")
    def _ordered(self) -> Periods:
        """The periods follow each other."""
        if not self.calibration_start <= self.calibration_end < self.warmup_end:
            raise ValueError("periods must be ordered: calibration, then warm-up")
        if self.scored_end is not None and self.scored_end <= self.warmup_end:
            raise ValueError("the scored period must end after the warm-up")
        return self


class HarnessConfig(BaseModel):
    """The harness configuration (private YAML; schema here).

    Attributes:
        data_dir: The input set directory (prices, actuals, weather, tank).
        calibration: ``calibration.json`` of ticket 03.
        mimirheim_config: The user's mimirheim configuration (battery, grid).
        battery: Name of the battery in that configuration.
        price_config: The price helper's configuration (formulas, interval).
        pv_config: The PV helper's configuration (arrays).
        cache_dir: Directory for cached artifacts (draw trace, power model).
        periods: The chronological split.
        element_kw: Electric power of the element when commanded.
        comfort_c: Comfort temperature at the outlet (spec §13.2).
        min_off_minutes: Minimum time between compressor runs (user).
        min_run_minutes: Minimum compressor run, or None while unknown
            (spec §21).
        post_2027_export_formula: The export formula from 2027-01-01.
        terminal_reference_cop: Reference COP of the terminal valuation
            (spec §12.6).
        fallback_band_c: The band used before ticket 05 tunes B0's band.
    """

    model_config = ConfigDict(extra="forbid")

    data_dir: Path
    calibration: Path
    mimirheim_config: Path
    battery: str
    price_config: Path
    pv_config: Path
    cache_dir: Path
    periods: Periods
    element_kw: float = Field(default=6.2, gt=0.0)
    comfort_c: float = 40.0
    min_off_minutes: int = Field(default=5, ge=0)
    min_run_minutes: int | None = Field(default=None, ge=1)
    post_2027_export_formula: str = "price - 0.01199"
    terminal_reference_cop: float = Field(default=3.0, gt=0.0)
    fallback_band_c: tuple[float, float] = (36.0, 46.0)

    @model_validator(mode="after")
    def _band(self) -> HarnessConfig:
        """The fallback band is ordered."""
        low, high = self.fallback_band_c
        if not low < high:
            raise ValueError("fallback_band_c must have low below high")
        return self


@dataclass(frozen=True)
class Battery:
    """The simulated battery (spec §3, §12.5), from the user's mimirheim configuration.

    Attributes:
        capacity_kwh: Usable capacity (the upper SOC limit).
        min_soc_kwh: Lower SOC limit.
        charge_kw: Maximum charge power (AC side).
        discharge_kw: Maximum discharge power (AC side).
        charge_efficiency: Share of AC charge energy stored.
        discharge_efficiency: Share of stored energy delivered as AC.
        wear_eur_per_kwh: Wear cost per kWh throughput (reported, not costed).
    """

    capacity_kwh: float
    min_soc_kwh: float
    charge_kw: float
    discharge_kw: float
    charge_efficiency: float
    discharge_efficiency: float
    wear_eur_per_kwh: float

    @property
    def round_trip_efficiency(self) -> float:
        """Charge times discharge efficiency."""
        return self.charge_efficiency * self.discharge_efficiency


def _segments(segments: Sequence[object] | None, discharge: bool) -> tuple[float, float]:
    """Total power and the efficiency of stacked segments all at full power.

    Charging stores ``sum(p_i eff_i)`` for ``sum(p_i)`` AC, so the efficiency
    is power-weighted; discharging delivers ``sum(p_i)`` AC for
    ``sum(p_i / eff_i)`` stored (mimirheim's SOC equation), so it is weighted
    harmonically. One efficiency for every power is an approximation of the
    stacked segments, exact for a single segment (the user's battery).
    """
    if not segments:
        raise ValueError("the harness supports batteries with charge and discharge segments only")
    power = sum(s.power_max_kw for s in segments)  # type: ignore[attr-defined]
    if power <= 0.0:
        raise ValueError("battery segments need positive power")
    if discharge:
        return power, power / sum(s.power_max_kw / s.efficiency for s in segments)  # type: ignore[attr-defined]
    return power, sum(s.power_max_kw * s.efficiency for s in segments) / power  # type: ignore[attr-defined]


def load_battery(mimirheim_config: Path, name: str) -> Battery:
    """Read one battery from the user's mimirheim configuration.

    Args:
        mimirheim_config: The configuration file (validated by mimirheim).
        name: The battery's name.

    Returns:
        The battery; several segments become one with their total power and
        efficiency at full power (see ``_segments``).

    Raises:
        KeyError: If the battery is not configured.
        ValueError: If it uses efficiency curves instead of segments (not
            supported by the harness).
    """
    battery = load_config(str(mimirheim_config)).batteries[name]
    charge_kw, charge_eff = _segments(battery.charge_segments, discharge=False)
    discharge_kw, discharge_eff = _segments(battery.discharge_segments, discharge=True)
    return Battery(
        capacity_kwh=battery.capacity_kwh,
        min_soc_kwh=battery.min_soc_kwh,
        charge_kw=charge_kw,
        discharge_kw=discharge_kw,
        charge_efficiency=charge_eff,
        discharge_efficiency=discharge_eff,
        wear_eur_per_kwh=battery.wear_cost_eur_per_kwh,
    )


@dataclass(frozen=True)
class Tariff:
    """Retail prices from spot prices, as the price helper computes them.

    Attributes:
        import_fn: ``(ts, price) -> EUR/kWh`` for import.
        export_fn: ``(ts, price) -> EUR/kWh`` for export until 2027-01-01.
        post_2027_export_fn: The export formula from 2027-01-01.
        interval_minutes: The billing interval (the helper's
            ``price_interval``): spot prices are averaged to it first.
    """

    import_fn: Callable[[datetime, float], float]
    export_fn: Callable[[datetime, float], float]
    post_2027_export_fn: Callable[[datetime, float], float]
    interval_minutes: int

    def retail(
        self, spot: Sequence[tuple[datetime, float]], scenario: TariffScenario = "2027"
    ) -> dict[datetime, tuple[float, float]]:
        """Import and export price per quarter.

        Args:
            spot: ``(quarter start, spot EUR/kWh)`` in time order.
            scenario: ``"2027"`` (main, spec §22): the post-2027 export
                formula for every quarter; ``"current"``: the configured
                export formula, switching to the post-2027 one at 2027-01-01.

        Returns:
            Per quarter ``(import, export)``; with an hourly billing interval
            the hour's mean spot price applies to its four quarters, as the
            helper publishes it.
        """
        buckets = dict(_aggregate_to_interval(list(spot), self.interval_minutes))
        out: dict[datetime, tuple[float, float]] = {}
        for ts, _ in spot:
            start = ts - timedelta(minutes=(ts.hour * 60 + ts.minute) % self.interval_minutes)
            price = buckets[start]
            net_metered = scenario == "current" and ts < NET_METERING_END
            export = self.export_fn if net_metered else self.post_2027_export_fn
            out[ts] = (self.import_fn(start, price), export(start, price))
        return out


def load_tariff(price_config: Path, post_2027_export_formula: str) -> Tariff:
    """Read the retail formulas and billing interval from the price helper's configuration.

    Args:
        price_config: The helper's YAML (section ``nordpool``).
        post_2027_export_formula: The export formula from 2027-01-01.

    Returns:
        The tariff.

    Raises:
        pydantic.ValidationError: If the section does not pass the helper's
            own schema (unknown fields, invalid formulas).
    """
    section = NordpoolApiConfig.model_validate(yaml.safe_load(price_config.read_text())["nordpool"])
    return Tariff(
        import_fn=_compile_formula(section.import_formula),
        export_fn=_compile_formula(section.export_formula),
        post_2027_export_fn=_compile_formula(post_2027_export_formula),
        interval_minutes=_INTERVAL_MINUTES[section.price_interval],
    )


def load_harness(path: Path) -> HarnessConfig:
    """Load the harness configuration; relative paths resolve against its directory.

    Args:
        path: The harness YAML.

    Returns:
        The configuration.
    """
    raw = yaml.safe_load(path.read_text())
    config = HarnessConfig.model_validate(raw)
    base = path.parent

    def resolve(p: Path) -> Path:
        p = p.expanduser()
        return p if p.is_absolute() else (base / p).resolve()

    return config.model_copy(
        update={
            name: resolve(getattr(config, name))
            for name in ("data_dir", "calibration", "mimirheim_config", "price_config", "pv_config", "cache_dir")
        }
    )
