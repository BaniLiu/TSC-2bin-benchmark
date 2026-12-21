import csv
import tempfile
import unittest
from types import SimpleNamespace

from common.green_time import GreenTimeRecorder
from world.green_split import GreenSplitExecutor


class FakeTL:
    def setPhase(self, tid, phase): pass
    def setPhaseDuration(self, tid, duration): pass


class GreenTimeTest(unittest.TestCase):
    def run_policy(self, action_fn, cycle=10, horizon=60, warmup=20):
        ex = GreenSplitExecutor(SimpleNamespace(trafficlight=FakeTL()),
                                [SimpleNamespace(id="A"), SimpleNamespace(id="B")], green_cycle_s=cycle)
        rec = GreenTimeRecorder("P", 1, ["A", "B"], warmup, {"H": 2500, "V": 7500},
                                GreenSplitExecutor.H_PHASE, GreenSplitExecutor.V_PHASE)
        actions = [5, 5]
        for second in range(horizon):
            if second % ex.physical_cycle_s == 0:
                actions = action_fn(second)
                rec.on_decision(second, actions, ex)
            ex.before_step(actions)
            rec.on_step(second, ex)
        return rec

    def test_served_green_and_patterns(self):
        # A: alternates 2/8 then 8/2; B: always all-V (H = 0).
        rec = self.run_policy(lambda t: [2 if (t // 10) % 2 == 0 else 8, 0])
        s = rec.summary()
        a, b = s["per_tls"]["A"], s["per_tls"]["B"]
        self.assertEqual(a["H_green_s"] + a["V_green_s"], 40)          # post-warm-up seconds only
        self.assertEqual((a["H_green_s"], b["H_green_s"]), (20, 0))     # 2+8+2+8 ; never H
        self.assertEqual(a["split_change_rate"], 1.0)
        self.assertEqual((a["extreme_share"], b["extreme_share"]), (0.0, 1.0))
        self.assertAlmostEqual(s["network_H_green_share"], 20 / 80)
        self.assertEqual(s["demand_H_share"], 0.25)
        self.assertEqual(s["H_green_s_distribution"], {"0": 0.5, "2": 0.25, "8": 0.25})
        with tempfile.TemporaryDirectory() as tmp:
            rows = list(csv.reader(rec.write(tmp).open(encoding="utf-8")))
            self.assertEqual(rows[0], ["time_s", "green_cycle_s", "H_green_s_A", "H_green_s_B"])
            self.assertEqual(rows[1], ["20", "10", "2", "0"])

    def test_long_fixed_time_cycle(self):
        s = self.run_policy(lambda t: [5, 5], cycle=80, horizon=400, warmup=80).summary()
        self.assertEqual(s["green_cycle_s"], 80)
        self.assertEqual(s["mean_H_green_s_per_cycle"], 40)
        self.assertAlmostEqual(s["network_H_green_share"], 0.5)


if __name__ == "__main__":
    unittest.main()
