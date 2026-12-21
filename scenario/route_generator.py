"""Generate turning probabilities and bounded, deterministic SUMO routes."""
from pathlib import Path
import random
import xml.etree.ElementTree as ET

from .scenario_config import CONFIG, ScenarioConfig


def generate_routes(net_path: Path, flow_path: Path, output: Path,
                    config: ScenarioConfig = CONFIG) -> tuple[Path, Path]:
    net = ET.parse(net_path).getroot()
    relations = {}
    for conn in net.findall("connection"):
        direction = conn.get("dir")
        if direction not in ("l", "s", "r"):
            continue
        key = (conn.get("from"), conn.get("to"))
        relations[key] = {"l": config.left_ratio, "s": config.straight_ratio,
                          "r": config.right_ratio}[direction]
    turns_path = Path(output).with_name("turn_ratios.turns.xml")
    root = ET.Element("edgeRelations")
    interval = ET.SubElement(root, "interval", begin="0", end=str(config.duration_s))
    for (src, dst), probability in sorted(relations.items()):
        ET.SubElement(interval, "edgeRelation", **{"from": src, "to": dst,
                                                   "probability": str(probability)})
    ET.ElementTree(root).write(turns_path, encoding="utf-8", xml_declaration=True)
    junctions = {j.get("id"): j for j in net.findall("junction")
                 if not j.get("id", "").startswith(":")}
    xs = [float(j.get("x")) for j in junctions.values()]
    ys = [float(j.get("y")) for j in junctions.values()]
    min_x, max_x, min_y, max_y = min(xs), max(xs), min(ys), max(ys)
    edges = {e.get("id"): e for e in net.findall("edge") if not e.get("id", "").startswith(":")}
    options = {}
    for conn in net.findall("connection"):
        direction = conn.get("dir")
        if direction in ("l", "s", "r"):
            options.setdefault(conn.get("from"), {})[conn.get("to")] = {
                "l": config.left_ratio, "s": config.straight_ratio,
                "r": config.right_ratio}[direction]
    flow_root = ET.parse(flow_path).getroot()
    rng = random.Random(config.seed)
    vehicles = []

    def is_exit(edge_id):
        junction = junctions[edges[edge_id].get("to")]
        x, y = float(junction.get("x")), float(junction.get("y"))
        return x in (min_x, max_x) or y in (min_y, max_y)

    for flow in flow_root.findall("flow"):
        count = int(flow.get("number"))
        entry = flow.get("from")
        # Static flows span [0, duration); time-varying flows carry their own period.
        begin = float(flow.get("begin", 0))
        end = float(flow.get("end", config.duration_s))
        interval = (end - begin) / count
        for index in range(count):
            for attempt in range(500):
                route = [entry]
                visited_nodes = {edges[entry].get('from'), edges[entry].get('to')}
                while not is_exit(route[-1]) and len(route) < len(edges):
                    choices = [(edge, weight) for edge, weight in options.get(route[-1], {}).items()
                               if edges[edge].get('to') not in visited_nodes]
                    if not choices:
                        break
                    next_edge = rng.choices([c[0] for c in choices], [c[1] for c in choices])[0]
                    route.append(next_edge)
                    visited_nodes.add(edges[next_edge].get('to'))
                if is_exit(route[-1]):
                    break
            else:
                raise RuntimeError(f"Could not route from {entry} without loops")
            depart = begin + index * interval + rng.random() * interval
            vehicles.append((depart, f"{flow.get('id')}_{index}", route))
    route_root = ET.Element("routes")
    vtype = flow_root.find("vType")
    if vtype is not None:
        route_root.append(vtype)
    for depart, vid, route in sorted(vehicles):
        vehicle = ET.SubElement(route_root, "vehicle", id=vid, type="car",
                                depart=f"{depart:.3f}", departLane="best", departSpeed="max")
        ET.SubElement(vehicle, "route", edges=" ".join(route))
    ET.ElementTree(route_root).write(output, encoding="utf-8", xml_declaration=True)
    return Path(output), turns_path
