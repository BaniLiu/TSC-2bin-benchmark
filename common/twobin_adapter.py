"""Frozen 2bin deployment adapter migrated from MacLight-benchmark.

Source of truth: ``MacLight-benchmark/test_models.py``
(``net_graph_edge_lengths_km``, ``build_link_density_axis_mapping``,
``edge_density_veh_per_km``, ``aggregate_density(mode="mean")`` and
``link_density_state_to_2bin``).

State for each signalized intersection i::

    L_e = Euclidean distance between the from/to junction centres of edge e (km)
    K_d = mean_{e in E_d} N_e / L_e,        d in {V, H}
    s_i = [K_V, K_H]

``N_e`` is ``edge.getLastStepVehicleNumber`` and therefore counts all lanes of
the edge. No lane-count division, no k_jam scaling, no clipping. This is an
empirical deployment adapter, not a physical per-lane density: on a 2-lane
Net_Gen edge the value is about twice the per-lane density, on a 3-lane
MacLight edge about three times. Do not tune it on test results.

Action: the frozen DQN outputs raw ``a`` = vertical green seconds. The
TSC-2bin ``GreenSplitExecutor`` takes horizontal green seconds, so the
executor action is ``10 - a``.
"""

from __future__ import annotations

import math
import xml.etree.ElementTree as ET
from pathlib import Path

ADAPTER_ID = "maclight_mean_edge_density_v1"
STATE_ORDER = ("V", "H")
EFFECTIVE_GREEN_CYCLE_S = 10

CONTRACT = {
    "adapter_id": ADAPTER_ID,
    "source": "MacLight-benchmark/test_models.py link_density_state_to_2bin(agg_mode='mean')",
    "state_order": list(STATE_ORDER),
    "state": "per axis: arithmetic mean over incoming edges of edge vehicle count / graph edge length (veh/km)",
    "edge_length": "Euclidean distance between from/to junction centres in net.xml, km (not SUMO lane length)",
    "vehicle_count": "edge.getLastStepVehicleNumber (all lanes of the edge)",
    "lane_count_division": False,
    "kjam_scaling": False,
    "clipping": False,
    "axis_rule": "H if |dx| > |dy| between from/to junction centres, else V",
    "raw_action": "vertical green seconds (argmax Q, deterministic)",
    "executor_action": "horizontal green seconds = 10 - raw_action",
}


def _junction_centres(net_root):
    return {j.get("id"): (float(j.get("x")), float(j.get("y")))
            for j in net_root.findall("junction")
            if not j.get("id", "").startswith(":")}


def graph_edges(net_file: str | Path) -> dict[str, dict]:
    """Return {edge_id: {"length_km", "axis"}} for every non-internal edge."""
    root = ET.parse(net_file).getroot()
    centres = _junction_centres(root)
    edges = {}
    for edge in root.findall("edge"):
        edge_id = edge.get("id", "")
        if edge_id.startswith(":") or edge.get("function") == "internal":
            continue
        (x0, y0), (x1, y1) = centres[edge.get("from")], centres[edge.get("to")]
        length_km = math.hypot(x1 - x0, y1 - y0) / 1000.0
        edges[edge_id] = {"length_km": length_km,
                          "axis": "H" if abs(x1 - x0) > abs(y1 - y0) else "V"}
    return edges


def build_layout(net_file: str | Path, incoming_edges_by_tls: dict[str, list[str]],
                 expected_edges_per_axis: int | None = 2) -> dict[str, dict]:
    """Freeze, per TLS, the incoming edges of each axis and their graph lengths."""
    edges = graph_edges(net_file)
    layout = {}
    for tls_id, incoming in incoming_edges_by_tls.items():
        unique = sorted(set(incoming))
        entry = {"V_edges": [], "H_edges": [], "length_km": {}}
        for edge_id in unique:
            if edge_id not in edges:
                raise ValueError(f"{tls_id}: incoming edge {edge_id} not in {net_file}")
            if edges[edge_id]["length_km"] <= 0:
                raise ValueError(f"Nonpositive graph edge length: {edge_id}")
            entry[f"{edges[edge_id]['axis']}_edges"].append(edge_id)
            entry["length_km"][edge_id] = edges[edge_id]["length_km"]
        if expected_edges_per_axis is not None:
            for axis in STATE_ORDER:
                if len(entry[f"{axis}_edges"]) != expected_edges_per_axis:
                    raise ValueError(f"{tls_id}: expected {expected_edges_per_axis} incoming "
                                     f"{axis} edges, found {entry[f'{axis}_edges']}")
        layout[tls_id] = entry
    return layout


def mean_edge_density(values: list[float]) -> float:
    return float(sum(values) / len(values)) if values else 0.0


def state(engine, layout_entry: dict) -> list[float]:
    """[K_V, K_H] for one TLS from the live SUMO engine (libsumo or traci)."""
    out = []
    for axis in STATE_ORDER:
        densities = [engine.edge.getLastStepVehicleNumber(e) / layout_entry["length_km"][e]
                     for e in layout_entry[f"{axis}_edges"]]
        out.append(mean_edge_density(densities))
    return out


def executor_action(raw_vertical_green: int) -> int:
    raw = int(raw_vertical_green)
    if not 0 <= raw <= EFFECTIVE_GREEN_CYCLE_S:
        raise ValueError(f"2bin raw action must be in 0..10, got {raw}")
    return EFFECTIVE_GREEN_CYCLE_S - raw
