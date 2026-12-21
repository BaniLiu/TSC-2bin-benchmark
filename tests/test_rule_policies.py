import sys, unittest
from pathlib import Path
from types import SimpleNamespace
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import evaluate_run1 as E


class FakeEngine:
    def __init__(self, edge_counts=None, lane_counts=None, links=None):
        self.edge = SimpleNamespace(getLastStepVehicleNumber=lambda e: edge_counts[e])
        self.lane = SimpleNamespace(getLastStepVehicleNumber=lambda l: lane_counts[l])
        self.trafficlight = SimpleNamespace(getControlledLinks=lambda tid: links)


class RulePolicyTest(unittest.TestCase):
    def test_share_rounding_and_zero(self):
        self.assertEqual(E.share_to_h_action(0, 0), 5)
        self.assertEqual(E.share_to_h_action(-3, -1), 5)
        self.assertEqual(E.share_to_h_action(1, 3), 2)      # 2.5 -> banker's rounding 2
        self.assertEqual(E.share_to_h_action(3, 1), 8)      # 7.5 -> 8
        self.assertEqual(E.share_to_h_action(5, -2), 10)    # negative weight ignored
        self.assertEqual(E.share_to_h_action(0, 4), 0)

    def test_proportional_uses_mean_edge_density(self):
        orient = {"n": "V", "s": "V", "e": "H", "w": "H"}
        km = {"n": 0.2, "s": 0.2, "e": 0.2, "w": 0.2}
        eng = FakeEngine(edge_counts={"n": 6, "s": 2, "e": 2, "w": 2})   # K_V 20, K_H 10
        self.assertEqual(E.twobin_mean_state(eng, ["n", "s", "e", "w"], orient, km), [20.0, 10.0])
        self.assertEqual(E.proportional_action(eng, ["n", "s", "e", "w"], orient, km), 3)

    def test_back_pressure_movement_pressure(self):
        orient = {"nIn": "V", "eIn": "H"}
        links = [[("nIn_0", "sOut_0", "v1")], [("nIn_0", "sOut_0", "v2")],   # duplicate pair counted once
                 [("nIn_1", "wOut_0", "v3")], [("eIn_0", "wOut_0", "v4")]]
        eng = FakeEngine(lane_counts={"nIn_0": 8, "nIn_1": 4, "sOut_0": 2, "wOut_0": 6, "eIn_0": 9},
                         links=links)
        pl = E.build_pressure_links(eng, ["A"], orient)["A"]
        self.assertEqual(E.axis_pressures(eng, pl), {"V": (8 - 2) + (4 - 6), "H": 9 - 6})
        self.assertEqual(E.back_pressure_action(eng, pl), 4)   # 10*3/7 = 4.3


if __name__ == "__main__":
    unittest.main()
