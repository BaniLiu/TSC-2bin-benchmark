"""Static validation and auditable movement tables for the canonical network."""
import csv
from collections import Counter
import itertools
import json
from pathlib import Path
import xml.etree.ElementTree as ET

from .scenario_config import CONFIG, ScenarioConfig


def _write_csv(path: Path, rows: list[dict], columns: list[str]) -> None:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)


def validate_network(net_path: Path, report_dir: Path) -> dict:
    root = ET.parse(net_path).getroot()
    junctions = {j.get("id"): j for j in root.findall("junction")}
    edges = {e.get("id"): e for e in root.findall("edge")}
    tls = root.findall("tlLogic")
    if len(tls) != 16:
        raise AssertionError(f"Expected 16 TLS; got {len(tls)}")
    movement_rows, summary_rows, conflict_rows = [], [], []
    for logic in tls:
        tid = logic.get("id")
        phases = logic.findall("phase")
        if len(phases) != 2 or any("y" in p.get("state", "") for p in phases):
            raise AssertionError(f"{tid}: expected two physical green phases")
        conn = [c for c in root.findall("connection") if c.get("tl") == tid]
        junction = junctions[tid]
        requests = {int(r.get("index")): r for r in junction.findall("request")}
        internal = junction.get("intLanes", "").split()
        rows = []
        for c in conn:
            from_edge = edges[c.get("from")]
            to_edge = edges[c.get("to")]
            # Net_Gen edges are axis-aligned; use geometry rather than lane names.
            src = junctions[from_edge.get("from")]
            dst = junctions[to_edge.get("to")]
            dx = float(junction.get("x")) - float(src.get("x"))
            dy = float(junction.get("y")) - float(src.get("y"))
            axis = "H" if abs(dx) > abs(dy) else "V"
            index = int(c.get("linkIndex"))
            via = c.get("via")
            # SUMO omits first segments of some left-turn internal lanes from
            # junction.intLanes, replacing them with continuation lanes.
            # Their :TLS_<request>_<lane> prefix identifies the request.
            request_index = internal.index(via) if via in internal else None
            if request_index is None and via and via.startswith(f":{tid}_"):
                request_index = int(via[len(tid) + 2:].split("_", 1)[0])
            if request_index is None or request_index not in requests:
                raise AssertionError(f"{tid}: unresolved junction request for {via}")
            if index >= len(phases[0].get("state")):
                raise AssertionError(f"{tid}: signal index exceeds phase state")
            row = {"tls": tid, "link_index": index, "from": c.get("from"),
                   "to": c.get("to"), "from_lane": c.get("fromLane"),
                   "to_lane": c.get("toLane"), "via": via, "dir": c.get("dir"),
                   "axis": axis, "request_index": request_index,
                   "phase0": phases[0].get("state")[index],
                   "phase1": phases[1].get("state")[index]}
            rows.append((row, requests[request_index]))
            movement_rows.append(row)
        if {r[0]["link_index"] for r in rows} != set(range(len(phases[0].get("state")))):
            raise AssertionError(f"{tid}: incomplete signal-to-movement mapping")
        phase_axes = []
        for pidx, phase in enumerate(phases):
            state = phase.get("state")
            protected_axes = {r["axis"] for r, _ in rows if state[r["link_index"]] == "G"}
            if len(protected_axes) != 1:
                raise AssertionError(f"{tid} phase {pidx}: no unique protected axis")
            phase_axis = protected_axes.pop()
            phase_axes.append(phase_axis)
            for row, req in rows:
                char = state[row["link_index"]]
                expected = "g" if row["dir"] == "l" else "G"
                if row["axis"] == phase_axis and char != expected:
                    raise AssertionError(f"{tid} phase {pidx}: {row['dir']} on {row['axis']} is {char}, expected {expected}")
                if row["axis"] != phase_axis and char != "r":
                    raise AssertionError(f"{tid} phase {pidx}: cross-axis movement active")
                if char == "g" and row["dir"] == "l" and "1" not in req.get("response", ""):
                    raise AssertionError(f"{tid} phase {pidx}: permissive left has no yield response")
            protected = [(r, req) for r, req in rows if state[r["link_index"]] == "G"]
            for (a, ra), (b, rb) in itertools.combinations(protected, 2):
                ia, ib = a["request_index"], b["request_index"]
                if ra.get("foes", "")[::-1][ib] == "1" or rb.get("foes", "")[::-1][ia] == "1":
                    conflict_rows.append({"tls": tid, "phase": pidx,
                                          "link_a": a["link_index"], "link_b": b["link_index"]})
            summary_rows.append({"tls": tid, "phase": pidx, "axis": phase_axis,
                                 "state": state, "G": state.count("G"),
                                 "g": state.count("g"), "r": state.count("r"),
                                 "movements": len(rows)})
        if set(phase_axes) != {"H", "V"}:
            raise AssertionError(f"{tid}: expected H/V phase pair")
    report_dir.mkdir(parents=True, exist_ok=True)
    _write_csv(report_dir / "tls_summary.csv", summary_rows,
               ["tls", "phase", "axis", "state", "G", "g", "r", "movements"])
    _write_csv(report_dir / "tls_movements.csv", movement_rows,
               ["tls", "link_index", "from", "to", "from_lane", "to_lane", "via", "dir", "axis", "request_index", "phase0", "phase1"])
    _write_csv(report_dir / "tls_conflicts.csv", conflict_rows,
               ["tls", "phase", "link_a", "link_b"])
    if conflict_rows:
        raise AssertionError(f"Protected conflicts: {len(conflict_rows)}")
    return {"tls": len(tls), "phase_rows": len(summary_rows),
            "movements": len(movement_rows), "protected_conflicts": len(conflict_rows),
            "phase0_axis": summary_rows[0]["axis"], "phase1_axis": summary_rows[1]["axis"]}


def validate_demand(net_path: Path, route_path: Path, turns_path: Path,
                    config: ScenarioConfig = CONFIG) -> dict:
    net = ET.parse(net_path).getroot()
    routes = ET.parse(route_path).getroot()
    turns = ET.parse(turns_path).getroot()
    nodes = {j.get('id'): (float(j.get('x')), float(j.get('y')))
             for j in net.findall('junction')}
    edge_map = {e.get('id'): e for e in net.findall('edge') if not e.get('id', '').startswith(':')}
    for edge in edge_map.values():
        a, b = nodes[edge.get('from')], nodes[edge.get('to')]
        distance = abs(a[0] - b[0]) + abs(a[1] - b[1])
        target = config.horizontal_block_m if a[1] == b[1] else config.vertical_block_m
        assert abs(distance - target) < 0.01, (edge.get('id'), distance)
        lanes = edge.findall('lane')
        assert len(lanes) == config.lanes_per_direction
        # NetConvert serializes speed to two decimals in net.xml.
        assert all(abs(float(l.get('speed')) - config.speed_mps) < 0.01 for l in lanes)
    vehicle_type = routes.find('vType')
    assert vehicle_type.get('carFollowModel') == 'IDM'
    assert vehicle_type.get('vClass') == 'passenger'
    assert abs(float(vehicle_type.get('accel')) - 2.6) < 1e-9
    assert abs(float(vehicle_type.get('decel')) - 4.5) < 1e-9
    assert abs(float(vehicle_type.get('sigma')) - 0.5) < 1e-9
    assert abs(float(vehicle_type.get('length')) - 5.0) < 1e-9
    assert abs(float(vehicle_type.get('minGap')) - 2.5) < 1e-9
    assert abs(float(vehicle_type.get('maxSpeed')) - config.speed_mps) < 1e-5
    allowed = {(c.get('from'), c.get('to')) for c in net.findall('connection')}
    turn_by_pair = {(c.get('from'), c.get('to')): c.get('dir') for c in net.findall('connection')}
    vehicles = routes.findall('vehicle')
    counts = {'H': 0, 'V': 0}
    actual_turns = Counter()
    max_edges = 0
    for vehicle in vehicles:
        axis = vehicle.get('id')[0]
        counts[axis] += 1
        depart = float(vehicle.get('depart'))
        assert 0 <= depart < config.duration_s
        path = vehicle.find('route').get('edges').split()
        assert len(path) == len(set(path)), vehicle.get('id')
        visited_nodes = [edge_map[path[0]].get('from')] + [edge_map[e].get('to') for e in path]
        assert len(visited_nodes) == len(set(visited_nodes)), vehicle.get('id')
        assert all((a, b) in allowed for a, b in zip(path, path[1:])), vehicle.get('id')
        actual_turns.update(turn_by_pair[a, b] for a, b in zip(path, path[1:]))
        final = nodes[edge_map[path[-1]].get('to')]
        assert final[0] in (0, (config.grid_width - 1) * config.horizontal_block_m) or final[1] in (
            0, (config.grid_height - 1) * config.vertical_block_m)
        max_edges = max(max_edges, len(path))
    assert len(vehicles) == config.demand_vph
    assert counts == {'H': config.demand_vph // 2, 'V': config.demand_vph // 2}
    turn_probabilities = {float(r.get('probability')) for r in turns.findall('.//edgeRelation')}
    assert turn_probabilities == {config.left_ratio, config.straight_ratio, config.right_ratio}
    actual_turn_ratios = {key: actual_turns[key] / sum(actual_turns.values()) for key in ('l', 's', 'r')}
    for key, target in (('l', config.left_ratio), ('s', config.straight_ratio), ('r', config.right_ratio)):
        assert abs(actual_turn_ratios[key] - target) < 0.02
    return {'scheduled': len(vehicles), 'H_scheduled': counts['H'],
            'V_scheduled': counts['V'], 'external_entries': 16,
            'per_entry_vph': config.demand_vph // 16,
            'per_lane_vph': config.demand_vph // (16 * config.lanes_per_direction),
            'max_route_edges': max_edges, 'all_routes_valid': True,
            'lane_speed_mps': config.speed_mps,
            'turn_probabilities_LSR': [config.left_ratio, config.straight_ratio, config.right_ratio],
            'actual_turn_ratios_LSR': [actual_turn_ratios[key] for key in ('l', 's', 'r')]}


def write_validation_report(net_path: Path, route_path: Path, turns_path: Path,
                            report_dir: Path) -> dict:
    phase = validate_network(net_path, report_dir)
    demand = validate_demand(net_path, route_path, turns_path)
    result = {'phase': phase, 'demand': demand}
    (report_dir / 'validation_summary.json').write_text(json.dumps(result, indent=2), encoding='utf-8')
    (report_dir / 'PHASE_AUDIT.md').write_text(
        '# Canonical Net_Gen two-phase audit\n\n'
        f"{phase['tls']} signalized intersections, {phase['phase_rows']} physical phase rows, "
        f"{phase['movements']} controlled movements and {phase['protected_conflicts']} protected G-G conflicts.\n\n"
        f"Every TLS has phase 0 = {phase['phase0_axis']} and phase 1 = {phase['phase1_axis']}. "
        'Each phase permits through/right G and left g on its active axis; the opposite axis is r. '
        'SUMO junction response bits for each permissive left turn are nonzero; '
        'this static check does not prove collision-free operation. '
        'See tls_summary.csv, tls_movements.csv and tls_conflicts.csv for per-TLS evidence.\n',
        encoding='utf-8')
    return result
