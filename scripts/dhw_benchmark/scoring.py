"""Cost settlement and terminal valuation (ticket 04, step 4c).

The main result is the marginal energy-cost proxy: per quarter, import at
the retail import price minus export at the retail export price, with the
prices of the run's tariff scenario (spec §22: the 2027 tariff is main).
For the current-tariff scenario the proportional net-metering allocation of
spec §14.5 is a sensitivity: per segment, before local 2027-01-01, a share
``min(1, import / export)`` of every export quarter's energy is valued at
the segment's mean retail import price over those quarters and the rest at
the quarter's export price; quarters from 2027 settle at the marginal
proxy.

Terminal valuation per segment (spec §12.6), reported raw and adjusted:
tank heat above the comfort temperature at the end, over all nodes, at the
segment's mean import price divided by the reference COP; battery energy
above its minimum at the mean import price times the round-trip
efficiency. It is approximate by construction.

This module prices energy; it does not simulate.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime

from dhw_benchmark.harness import NET_METERING_END, Battery
from dhw_benchmark.household import QUARTER_H
from dhw_benchmark.plant import COMFORT_TEMP_C, KWH_PER_LITRE_KELVIN


@dataclass(frozen=True)
class QuarterSettlement:
    """One quarter's energy and prices.

    Attributes:
        ts: Quarter start.
        import_kwh: Energy imported.
        export_kwh: Energy exported.
        import_price: Retail import price (EUR/kWh).
        export_price: Retail export price (EUR/kWh).
    """

    ts: datetime
    import_kwh: float
    export_kwh: float
    import_price: float
    export_price: float

    @property
    def cost_eur(self) -> float:
        """Marginal energy-cost proxy of the quarter."""
        return self.import_kwh * self.import_price - self.export_kwh * self.export_price


def quarter_cost(
    ts: datetime, import_kw: float, export_kw: float, import_price: float, export_price: float
) -> QuarterSettlement:
    """Settle one quarter at the marginal proxy.

    Args:
        ts: Quarter start.
        import_kw: Mean import power.
        export_kw: Mean export power.
        import_price: Retail import price.
        export_price: Retail export price.

    Returns:
        The settlement.
    """
    return QuarterSettlement(ts, import_kw * QUARTER_H, export_kw * QUARTER_H, import_price, export_price)


def net_metering_cost(quarters: Sequence[QuarterSettlement]) -> float:
    """Cost of one segment with the spec §14.5 proportional net-metering allocation.

    Args:
        quarters: The segment's settled quarters (current-tariff prices).

    Returns:
        The segment's cost in EUR.
    """
    before = [q for q in quarters if q.ts < NET_METERING_END]
    after = [q for q in quarters if q.ts >= NET_METERING_END]
    cost = sum(q.cost_eur for q in after)
    if not before:
        return cost
    imported = sum(q.import_kwh for q in before)
    exported = sum(q.export_kwh for q in before)
    share = min(1.0, imported / exported) if exported > 0.0 else 0.0
    mean_import = sum(q.import_price for q in before) / len(before)
    for q in before:
        credit = q.export_kwh * (share * mean_import + (1.0 - share) * q.export_price)
        cost += q.import_kwh * q.import_price - credit
    return cost


@dataclass(frozen=True)
class TerminalValue:
    """The terminal valuation of one segment.

    Attributes:
        tank_heat_kwh: Tank heat above the comfort temperature.
        tank_eur: Its value.
        battery_kwh: Battery energy above its minimum.
        battery_eur: Its value.
    """

    tank_heat_kwh: float
    tank_eur: float
    battery_kwh: float
    battery_eur: float

    @property
    def total_eur(self) -> float:
        """Tank plus battery value."""
        return self.tank_eur + self.battery_eur


def terminal_value(
    temps_c: Sequence[float],
    volumes_l: Sequence[float],
    soc_kwh: float,
    battery: Battery,
    mean_import_price: float,
    reference_cop: float,
) -> TerminalValue:
    """Value the end state of a segment (spec §12.6).

    Args:
        temps_c: Node temperatures at the end.
        volumes_l: Node volumes.
        soc_kwh: Battery stored energy at the end.
        battery: The battery.
        mean_import_price: The segment's mean retail import price.
        reference_cop: The fixed reference COP (3.0 by default).

    Returns:
        The valuation.
    """
    heat = sum(
        KWH_PER_LITRE_KELVIN * v * (t - COMFORT_TEMP_C)
        for t, v in zip(temps_c, volumes_l, strict=True)
        if t > COMFORT_TEMP_C
    )
    usable = max(0.0, soc_kwh - battery.min_soc_kwh)
    return TerminalValue(
        tank_heat_kwh=heat,
        tank_eur=heat * mean_import_price / reference_cop,
        battery_kwh=usable,
        battery_eur=usable * mean_import_price * battery.round_trip_efficiency,
    )
