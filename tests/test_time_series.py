import csv
import tempfile
import unittest
from pathlib import Path

from common.time_series import TimeSeriesRecorder, aggregate, check_against_summary


def run(policy, seed, out, warmup=5, horizon=12, vehicles_after=3):
    rec = TimeSeriesRecorder(policy, seed, warmup, green_cycle_s=10)
    inserted = completed = 0
    for t in range(1, horizon + 1):
        n = 10 if t <= warmup else vehicles_after   # warm-up rows deliberately different
        arrived = 4 if t <= warmup else 1
        inserted += 1
        completed += arrived
        rec.record(t, scheduled_so_far=t, inserted=inserted, completed=completed, departed=1,
                   arrived=arrived, latent=0 if t <= warmup else 2, speeds_mps=[5.0] * n,
                   free_flow_mps=10.0, actions=[5, 7], collisions_step=0, teleports_step=0)
    return rec, rec.write(out)


class TimeSeriesTest(unittest.TestCase):
    def test_warmup_flag_window_columns_and_check(self):
        with tempfile.TemporaryDirectory() as tmp:
            rec, path = run("2bin", 1000, tmp)
            rows = list(csv.DictReader(path.open(encoding="utf-8")))
            self.assertEqual(len(rows), 12)
            self.assertEqual([r["is_warmup"] for r in rows], ["1"] * 5 + ["0"] * 7)
            # Window columns stay zero during warm-up, then count only t > warm-up.
            self.assertEqual(float(rows[4]["TTT_analysis_cum_veh_h"]), 0.0)
            self.assertAlmostEqual(float(rows[-1]["TTT_analysis_cum_veh_h"]), 7 * 3 / 3600)
            self.assertEqual(rows[-1]["N_out_analysis_cum"], "7")
            # The rolling throughput is blank until a full post-warm-up 60 s window exists.
            self.assertEqual(rows[5]["throughput_60s_veh_h"], "")
            self.assertEqual(float(rows[4]["throughput_60s_veh_h"]), 4 * 3600.0)  # 4 arrivals/s during warm-up
            self.assertEqual(float(rows[0]["mean_H_green_s"]), 6.0)
            summary = {"analysis_seconds": 7, "total_travel_time_veh_h": 21 / 3600,
                       "inserted_analysis": 7, "completed_analysis": 7,
                       "average_latent_demand_veh": 2.0, "throughput_veh_h": 3600.0,
                       "average_network_accumulation_veh": 3.0}
            self.assertEqual(check_against_summary(path, summary)["status"], "ok")
            summary["total_travel_time_veh_h"] = 1.0
            self.assertEqual(check_against_summary(path, summary)["status"], "mismatch")

    def test_aggregate_uses_post_warmup_rows_only(self):
        with tempfile.TemporaryDirectory() as tmp:
            run("Fixed-Time", 1000, tmp, vehicles_after=2)
            run("Fixed-Time", 1001, tmp, vehicles_after=4)
            out = aggregate(tmp, plots=False)
            rows = list(csv.DictReader(Path(out["Fixed-Time"]).open(encoding="utf-8")))
            self.assertEqual([int(r["time_s"]) for r in rows], list(range(6, 13)))
            self.assertEqual(float(rows[0]["active_vehicles_mean"]), 3.0)
            self.assertEqual(float(rows[0]["active_vehicles_min"]), 2.0)
            self.assertEqual(float(rows[0]["active_vehicles_max"]), 4.0)


if __name__ == "__main__":
    unittest.main()
