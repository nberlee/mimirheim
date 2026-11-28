"""The household energy balance and the simulated battery (ticket 04, step 4c).

Per quarter (spec §3, plan R1): net load = uncontrolled base load + EV
charging - PV + heat-pump electricity + battery charge - battery discharge,
all as quarter means in kW; positive net load is imported, negative
exported. The battery follows the schedule step's setpoint within its power
and SOC limits, with its charge and discharge efficiencies (spec §12.5);
the same rule applies in every arm. Grid connection limits are not imposed
(the house physically draws what it needs); the caller counts exceedances.

This module balances energy; prices and costs live in ``scoring``.
"""

from __future__ import annotations

from dataclasses import dataclass

from dhw_benchmark.harness import Battery

QUARTER_H = 0.25


@dataclass(frozen=True)
class BatteryStep:
    """The battery over one quarter.

    Attributes:
        soc_kwh: Stored energy at the quarter's end.
        charge_kw: AC charge power (quarter mean).
        discharge_kw: AC discharge power (quarter mean).
        limited: The setpoint was cut by a power or SOC limit.
    """

    soc_kwh: float
    charge_kw: float
    discharge_kw: float
    limited: bool


def run_battery(battery: Battery, soc_kwh: float, setpoint_kw: float) -> BatteryStep:
    """Follow a setpoint for one quarter within the battery's limits.

    Args:
        battery: The battery.
        soc_kwh: Stored energy at the quarter's start.
        setpoint_kw: AC power, positive to charge, negative to discharge.

    Returns:
        The quarter.
    """
    if setpoint_kw >= 0.0:
        room = max(0.0, battery.capacity_kwh - soc_kwh) / (battery.charge_efficiency * QUARTER_H)
        power = min(setpoint_kw, battery.charge_kw, room)
        soc = soc_kwh + power * battery.charge_efficiency * QUARTER_H
        return BatteryStep(min(battery.capacity_kwh, soc), power, 0.0, power < setpoint_kw)
    wanted = -setpoint_kw
    available = max(0.0, soc_kwh - battery.min_soc_kwh) * battery.discharge_efficiency / QUARTER_H
    power = min(wanted, battery.discharge_kw, available)
    soc = soc_kwh - power / battery.discharge_efficiency * QUARTER_H
    return BatteryStep(max(battery.min_soc_kwh, soc), 0.0, power, power < wanted)


@dataclass(frozen=True)
class Balance:
    """One quarter's household balance (kW, quarter means).

    Attributes:
        net_kw: Net load (positive imports).
        import_kw: Grid import.
        export_kw: Grid export.
    """

    net_kw: float
    import_kw: float
    export_kw: float


def balance(
    base_kw: float, ev_kw: float, pv_kw: float, hp_kw: float, charge_kw: float, discharge_kw: float
) -> Balance:
    """The household balance of one quarter.

    Args:
        base_kw: Uncontrolled base load (without heat pump, EV and battery).
        ev_kw: EV charging, replayed.
        pv_kw: PV production.
        hp_kw: Heat-pump electricity (replay, aux, compressor, element).
        charge_kw: Battery AC charge.
        discharge_kw: Battery AC discharge.

    Returns:
        The balance.
    """
    net = base_kw + ev_kw - pv_kw + hp_kw + charge_kw - discharge_kw
    return Balance(net_kw=net, import_kw=max(0.0, net), export_kw=max(0.0, -net))
