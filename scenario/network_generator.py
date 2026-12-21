"""Generate the interior-signalized grid used by the Net_Gen reference.

Only geometry is inherited. RL controllers and import-time effects are excluded.
"""
from pathlib import Path
import shutil
import subprocess
import xml.etree.ElementTree as ET

from .scenario_config import CONFIG, ScenarioConfig


def find_sumo_binary(name: str) -> str:
    import os

    found = shutil.which(name)
    if found:
        return found
    if os.environ.get("SUMO_HOME"):
        candidate = Path(os.environ["SUMO_HOME"]) / "bin" / f"{name}.exe"
        if candidate.exists():
            return str(candidate)
    raise FileNotFoundError(f"{name} unavailable; set SUMO_HOME or add SUMO bin to PATH")


def generate_network(output: Path, config: ScenarioConfig = CONFIG) -> Path:
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    nodes = ET.Element("nodes")
    edges = ET.Element("edges")
    width, height = config.grid_width, config.grid_height
    if config.center_block_m is not None and not (0 < config.center_block_m < min(config.horizontal_block_m, config.vertical_block_m)):
        raise ValueError("center_block_m must be positive and shorter than both regular blocks")

    def axis_positions(count: int, block_m: int) -> list[int]:
        lengths = [block_m] * (count - 1)
        if config.center_block_m is not None:
            lengths[(count - 1) // 2] = config.center_block_m
        positions = [0]
        for length in lengths:
            positions.append(positions[-1] + length)
        return positions

    x_positions = axis_positions(width, config.horizontal_block_m)
    y_positions = axis_positions(height, config.vertical_block_m)
    included = {(x, y) for y in range(height) for x in range(width)
                if (0 < x < width - 1 and 0 < y < height - 1)
                or (x in (0, width - 1) and 0 < y < height - 1)
                or (y in (0, height - 1) and 0 < x < width - 1)}

    def node_id(x: int, y: int) -> str:
        return str(x + y * width)

    for x, y in sorted(included):
        ET.SubElement(nodes, "node", id=node_id(x, y),
                      x=str(x_positions[x]),
                      y=str(y_positions[y]),
                      type="traffic_light" if 0 < x < width - 1 and 0 < y < height - 1 else "priority")
    for x, y in sorted(included):
        for xx, yy in ((x + 1, y), (x, y + 1)):
            if (xx, yy) not in included:
                continue
            for a, b in (((x, y), (xx, yy)), ((xx, yy), (x, y))):
                edge = ET.SubElement(edges, "edge", id=f"{node_id(*a)}_{node_id(*b)}",
                                     **{"from": node_id(*a), "to": node_id(*b),
                                        "priority": "2", "numLanes": str(config.lanes_per_direction)})
                for lane in range(config.lanes_per_direction):
                    ET.SubElement(edge, "lane", index=str(lane), speed=f"{config.speed_mps:.8f}",
                                  width=str(config.lane_width_m))
    node_path, edge_path, net_path = output / "grid.nod.xml", output / "grid.edg.xml", output / "canonical_netgen_4x4.net.xml"
    ET.ElementTree(nodes).write(node_path, encoding="utf-8", xml_declaration=True)
    ET.ElementTree(edges).write(edge_path, encoding="utf-8", xml_declaration=True)
    subprocess.run([find_sumo_binary("netconvert"), "--node-files", str(node_path),
                    "--edge-files", str(edge_path), "--output-file", str(net_path),
                    "--no-turnarounds", "true", "--default.junctions.radius", "7",
                    "--tls.default-type", "static", "--tls.cycle.time", str(config.effective_green_cycle_s),
                    "--tls.yellow.time", "0", "--tls.layout", "opposites",
                    "--default.junctions.keep-clear", "true"], check=True, capture_output=True, text=True)
    return net_path
