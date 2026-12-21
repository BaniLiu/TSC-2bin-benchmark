"""Balanced, static external-boundary demand for T1_M_B_Static."""
from pathlib import Path
import xml.etree.ElementTree as ET

from .scenario_config import CONFIG, ScenarioConfig


def generate_flows(net_path: Path, output: Path, config: ScenarioConfig = CONFIG,
                   axis_demand_vph: dict[str, int] | None = None,
                   axis_profile: dict[str, list[tuple[float, float, int]]] | None = None) -> tuple[Path, dict]:
    """Boundary-entry flows. ``axis_profile`` (optional) gives time-varying demand as
    ``{"H": [(begin_s, end_s, vph), ...], "V": [...]}``; one flow per entry and period."""
    net = ET.parse(net_path).getroot()
    nodes = {n.get("id"): (float(n.get("x")), float(n.get("y"))) for n in net.findall("node")}
    # net.xml records junctions rather than nodes.
    if not nodes:
        nodes = {n.get("id"): (float(n.get("x")), float(n.get("y")))
                 for n in net.findall("junction") if not n.get("id", "").startswith(":")}
    xs = [point[0] for point in nodes.values()]
    ys = [point[1] for point in nodes.values()]
    min_x, max_x, min_y, max_y = min(xs), max(xs), min(ys), max(ys)
    edges = [e for e in net.findall("edge") if not e.get("id", "").startswith(":")]
    entries = []
    for edge in edges:
        src, dst = nodes.get(edge.get("from")), nodes.get(edge.get("to"))
        if src is None or dst is None:
            continue
        sx, sy = src
        dx, dy = dst
        boundary = sx in (min_x, max_x) or sy in (min_y, max_y)
        interior = min_x < dx < max_x and min_y < dy < max_y
        if boundary and interior:
            entries.append((edge.get("id"), "H" if sx != dx else "V"))
    h = sorted(e for e, axis in entries if axis == "H")
    v = sorted(e for e, axis in entries if axis == "V")
    if len(h) != 8 or len(v) != 8:
        raise ValueError(f"Expected 8 external entries per axis, got H={len(h)}, V={len(v)}")
    root = ET.Element("routes")
    ET.SubElement(root, "vType", id="car", vClass="passenger", carFollowModel="IDM",
                  accel="2.6", decel="4.5", sigma="0.5", length="5.0", minGap="2.5",
                  maxSpeed=f"{config.speed_mps:.8f}")
    if axis_profile is not None:
        return _profile_flows(root, h, v, output, config, axis_profile)
    demand_vph = axis_demand_vph or {"H": config.demand_vph // 2, "V": config.demand_vph // 2}
    if set(demand_vph) != {"H", "V"} or any(not isinstance(value, int) or value < 0 for value in demand_vph.values()):
        raise ValueError("axis_demand_vph must contain nonnegative integer H and V rates")
    if config.duration_s <= 0:
        raise ValueError("duration_s must be positive")
    demand = {axis: round(rate * config.duration_s / 3600)
              for axis, rate in demand_vph.items()}
    for axis, group in (("H", h), ("V", v)):
        axis_total = demand[axis]
        per_entry, remainder = divmod(axis_total, len(group))
        for index, edge in enumerate(group):
            ET.SubElement(root, "flow", id=f"{axis}_{edge}", type="car", **{"from": edge},
                          begin="0", end=str(config.duration_s), number=str(per_entry + (index < remainder)),
                          departLane="best", departSpeed="max")
    output = Path(output)
    ET.ElementTree(root).write(output, encoding="utf-8", xml_declaration=True)
    return output, {"H_entries": h, "V_entries": v, "H_scheduled": demand["H"],
                    "V_scheduled": demand["V"], "total_scheduled": sum(demand.values()),
                    "duration_s": config.duration_s,
                    "demand_vph": demand_vph,
                    "per_entry_vph": sum(demand_vph.values()) / (len(h) + len(v)),
                    "per_lane_vph": sum(demand_vph.values()) / ((len(h) + len(v)) * config.lanes_per_direction)}


def _profile_flows(root, h, v, output, config, axis_profile):
    if set(axis_profile) != {"H", "V"}:
        raise ValueError("axis_profile must contain H and V segment lists")
    scheduled = {"H": 0, "V": 0}
    segments_out = {}
    for axis, group in (("H", h), ("V", v)):
        previous_end = 0.0
        segments_out[axis] = []
        for k, (begin, end, rate) in enumerate(axis_profile[axis]):
            begin, end = float(begin), float(end)
            if not (begin == previous_end and end > begin and end <= config.duration_s):
                raise ValueError(f"{axis} demand segments must be contiguous within [0, {config.duration_s}]")
            if not isinstance(rate, int) or rate < 0:
                raise ValueError("segment demand must be a nonnegative integer veh/h")
            previous_end = end
            total = round(rate * (end - begin) / 3600)
            per_entry, remainder = divmod(total, len(group))
            for index, edge in enumerate(group):
                number = per_entry + (index < remainder)
                if number:
                    ET.SubElement(root, "flow", id=f"{axis}_{edge}_s{k}", type="car", **{"from": edge},
                                  begin=f"{begin:g}", end=f"{end:g}", number=str(number),
                                  departLane="best", departSpeed="max")
            scheduled[axis] += total
            segments_out[axis].append({"begin_s": begin, "end_s": end, "vph": rate, "scheduled": total})
        if previous_end != config.duration_s:
            raise ValueError(f"{axis} demand segments must end at {config.duration_s} s")
    output = Path(output)
    ET.ElementTree(root).write(output, encoding="utf-8", xml_declaration=True)
    return output, {"H_entries": h, "V_entries": v, "H_scheduled": scheduled["H"],
                    "V_scheduled": scheduled["V"], "total_scheduled": sum(scheduled.values()),
                    "duration_s": config.duration_s, "demand_profile": segments_out}
