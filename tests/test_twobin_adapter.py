"""The migrated 2bin adapter must reproduce MacLight-benchmark's mean edge density."""
import math
import unittest
import xml.etree.ElementTree as ET
from pathlib import Path
from types import SimpleNamespace

from common import twobin_adapter

ROOT = Path(__file__).resolve().parents[1]
NETGEN = ROOT / "data/tsc2bin/canonical_netgen_4x4/canonical_netgen_4x4.net.xml"


def maclight_reference_lengths(net_file):
    """Copy of MacLight-benchmark test_models.net_graph_edge_lengths_km."""
    net = ET.parse(net_file).getroot()
    junctions = {n.get("id"): (float(n.get("x")), float(n.get("y")))
                 for n in net.findall("junction") if not n.get("id", "").startswith(":")}
    lengths = {}
    for edge in net.findall("edge"):
        if edge.get("id", "").startswith(":"):
            continue
        (x0, y0), (x1, y1) = junctions[edge.get("from")], junctions[edge.get("to")]
        lengths[edge.get("id")] = math.hypot(x1 - x0, y1 - y0) / 1000.0
    return lengths


def incoming_edges(net_file):
    net = ET.parse(net_file).getroot()
    tls = {j.get("id") for j in net.findall("junction") if j.get("type") == "traffic_light"}
    out = {t: [] for t in tls}
    for edge in net.findall("edge"):
        if not edge.get("id", "").startswith(":") and edge.get("to") in tls:
            out[edge.get("to")].append(edge.get("id"))
    return out


class FakeEdges:
    def __init__(self, counts):
        self.counts = counts

    def getLastStepVehicleNumber(self, edge):
        return self.counts[edge]


class TwoBinAdapterTest(unittest.TestCase):
    def test_lengths_match_maclight(self):
        nets = [NETGEN]
        maclight_net = ROOT.parent / "MacLight-benchmark" / "env" / "map" / "ff.net.xml"  # optional sibling checkout
        if maclight_net.exists():
            nets.append(maclight_net)
        for net in nets:
            ours = {k: v["length_km"] for k, v in twobin_adapter.graph_edges(net).items()}
            self.assertEqual(ours, maclight_reference_lengths(net), net)

    def test_state_is_mean_of_edge_densities_in_V_H_order(self):
        layout = twobin_adapter.build_layout(NETGEN, incoming_edges(NETGEN))
        self.assertEqual(len(layout), 16)
        counts = {e: (i * 7) % 11 for i, e in enumerate(sorted(twobin_adapter.graph_edges(NETGEN)))}
        engine = SimpleNamespace(edge=FakeEdges(counts))
        for tls, entry in layout.items():
            expected = [sum(counts[e] / entry["length_km"][e] for e in entry[f"{a}_edges"]) / 2
                        for a in ("V", "H")]
            self.assertEqual(twobin_adapter.state(engine, entry), expected)

    def test_action_conversion(self):
        self.assertEqual([twobin_adapter.executor_action(a) for a in (0, 3, 10)], [10, 7, 0])
        with self.assertRaises(ValueError):
            twobin_adapter.executor_action(11)


if __name__ == "__main__":
    unittest.main()
