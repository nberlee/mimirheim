"""The calibrated installation model, loaded from ``calibration.json`` (ticket 04).

One place turns the calibration artifact into the objects the simulation
uses: the four-node parameters of a coil order, the fit settings (room,
cold water, auxiliary power, probe placement, node split) and the domain for
downstream clamping (plan amendment AG). A scenario may pick the other coil
order or another cold-water temperature (plan revision 2, R11).

This module only loads; it does not simulate.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

from dhw_benchmark.calib_fit import FitSettings, FourNodeParams
from dhw_benchmark.calib_heat import A_HIGH, A_LOW, CoilOrder, CopDomain


@dataclass(frozen=True)
class CalibratedModel:
    """The installation model of one scenario.

    Attributes:
        params: Four-node parameters.
        settings: Room, cold water, auxiliary power, coil order, probe
            placement and node split.
        domain: Calibrated source and supply range for clamping, or None.
    """

    params: FourNodeParams
    settings: FitSettings
    domain: CopDomain | None


def load_model(
    calibration: Path, coil_order: CoilOrder | None = None, cold_temp_c: float | None = None
) -> CalibratedModel:
    """Load a scenario's model from ``calibration.json``.

    Args:
        calibration: The calibration artifact.
        coil_order: The coil order, or None for the central one.
        cold_temp_c: A cold-water temperature override (scenario), or None.

    Returns:
        The model.
    """
    doc = json.loads(calibration.read_text())
    order: CoilOrder = coil_order or doc["central_coil_order"]
    entry = doc["models"][order]
    split_a, split_b = doc["settings"]["node_split"]
    settings = FitSettings(
        room_temp_c=doc["settings"]["room_temp_c"],
        cold_temp_c=doc["cold_water"]["c"] if cold_temp_c is None else cold_temp_c,
        aux_kw=doc["aux"]["kw"],
        coil_order=order,
        lower_node=A_LOW if doc["settings"]["lower_probe_node"] == "A_low" else A_HIGH,
        split_a=split_a,
        split_b=split_b,
    )
    source, supply = entry["domain"]["source_c"], entry["domain"]["supply_c"]
    domain = CopDomain(source[0], source[1], supply[0], supply[1]) if source and supply else None
    return CalibratedModel(params=FourNodeParams(**entry["parameters"]), settings=settings, domain=domain)
