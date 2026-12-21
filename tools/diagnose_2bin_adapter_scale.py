"""Offline alpha=1 versus alpha=2 Q/action sensitivity on frozen Run1/Run2 traces."""

from collections import Counter
import csv
import hashlib
import json
from pathlib import Path
import statistics

import torch
from torch import nn


ROOT = Path(__file__).resolve().parents[1]
INPUT_DIR = ROOT / "artifacts" / "2bin_mapping"
OUTPUT_DIR = INPUT_DIR / "adapter_sensitivity"
MODEL_PATH = ROOT / "2bin_policy.pt"
EXPECTED_SHA256 = "8d7226eaa21263a1a2c362b12ca13a9b5b572a7ce1ce85d723bd35e73762c97d"
MACLIGHT_DETAIL = {
    "block_normal_idm": Path("C:/Code/MacLight-main/data/test_data_2bin_mean_idm/block_normal_idm/test_detail.csv"),
    "U_P_AS_idm": Path("C:/Code/MacLight-main/data/test_data/U_P_AS_idm/test_detail.csv"),
}


class DQN(nn.Module):
    def forward(self, x):
        x = x.flatten(start_dim=1)
        return self.out(torch.relu(self.fc2(torch.relu(self.fc1(x)))))


def quantile(values, p):
    ordered = sorted(values)
    position = (len(ordered) - 1) * p / 100
    lo = int(position)
    fraction = position - lo
    return ordered[lo] * (1 - fraction) + ordered[min(lo + 1, len(ordered) - 1)] * fraction


def describe(values):
    return {"min": min(values), "mean": statistics.mean(values),
            "p50": quantile(values, 50), "p90": quantile(values, 90),
            "p99": quantile(values, 99), "max": max(values)}


def load_historical_hist(path):
    counts = Counter()
    with path.open(newline="", encoding="utf-8-sig") as handle:
        for row in csv.DictReader(handle):
            if row["Algorithm"] == "2bin":
                for raw_v, count in json.loads(row["raw_2bin_action_hist_json"]).items():
                    counts[10 - int(raw_v)] += int(count)
    if sum(counts.values()) == 0:
        raise ValueError(f"No historical 2bin action counts: {path}")
    return [counts[a] for a in range(11)]


def total_variation(a, b):
    return 0.5 * sum(abs(x / sum(a) - y / sum(b)) for x, y in zip(a, b))


def run_diagnostic(run, model, historical):
    trace_path = INPUT_DIR / f"state_action_trace_{run}.csv"
    with trace_path.open(newline="", encoding="utf-8") as handle:
        rows = [row for row in csv.DictReader(handle) if int(row["time_s"]) >= 900]
    if len(rows) != 84000:
        raise ValueError(f"Expected 84,000 post-warm-up decisions in {run}, got {len(rows)}")
    states = torch.tensor([[float(row["k_V"]), float(row["k_H"])] for row in rows], dtype=torch.float32)
    with torch.no_grad():
        q1 = torch.cat([model(batch) for batch in states.split(4096)])
        q2 = torch.cat([model(2 * batch) for batch in states.split(4096)])
    if q1.shape != (84000, 11) or q2.shape != (84000, 11):
        raise ValueError("Expected 11 Q-values per decision")
    for i in (0, 1, len(rows) // 2, len(rows) - 1):
        saved_q = torch.tensor(json.loads(rows[i]["q_values"]), dtype=torch.float32)
        if not torch.allclose(q1[i], saved_q, atol=1e-5, rtol=1e-5):
            raise ValueError(f"Frozen-trajectory Q check failed: {run}, row {i}")
    action_v_1 = q1.argmax(dim=1).tolist()
    action_v_2 = q2.argmax(dim=1).tolist()
    top1 = q1.topk(2, dim=1).values
    top2 = q2.topk(2, dim=1).values
    margins1 = (top1[:, 0] - top1[:, 1]).tolist()
    margins2 = (top2[:, 0] - top2[:, 1]).tolist()
    q_mean_abs_change = float((q2 - q1).abs().mean())
    if any(10 - a != int(row["H_green"]) for a, row in zip(action_v_1, rows)):
        raise ValueError(f"Alpha=1 does not reproduce saved actions in {run}")

    output_path = OUTPUT_DIR / f"{run}_decisions.csv"
    with output_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(("seed", "time_s", "intersection_id", "k_V_physical", "k_H_physical",
                         "alpha1_input_V", "alpha1_input_H", "alpha2_input_V", "alpha2_input_H",
                         "alpha1_q_values_raw_V_action_0_to_10", "alpha2_q_values_raw_V_action_0_to_10",
                         "alpha1_q_margin", "alpha2_q_margin", "alpha1_raw_V_action", "alpha2_raw_V_action",
                         "alpha1_H_green", "alpha1_V_green", "alpha2_H_green", "alpha2_V_green"))
        for i, row in enumerate(rows):
            kv, kh = states[i].tolist()
            writer.writerow((row["seed"], row["time_s"], row["intersection_id"], kv, kh,
                             kv, kh, 2 * kv, 2 * kh,
                             json.dumps(q1[i].tolist()), json.dumps(q2[i].tolist()),
                             margins1[i], margins2[i], action_v_1[i], action_v_2[i],
                             10 - action_v_1[i], action_v_1[i], 10 - action_v_2[i], action_v_2[i]))

    modes = {}
    for alpha, actions, margins in (("1", action_v_1, margins1), ("2", action_v_2, margins2)):
        hist = [sum(a == 10 - raw_v for raw_v in actions) for a in range(11)]
        modes[alpha] = {
            "input_k_H": describe([int(alpha) * float(row["k_H"]) for row in rows]),
            "input_k_V": describe([int(alpha) * float(row["k_V"]) for row in rows]),
            "H_action_histogram": hist,
            "H_action_percent": [100 * x / len(rows) for x in hist],
            "mean_H_green_s": sum(a * hist[a] for a in range(11)) / len(rows),
            "mean_V_green_s": 10 - sum(a * hist[a] for a in range(11)) / len(rows),
            "q_margin": describe(margins),
            "q_margin_below_0_1_fraction": sum(x < 0.1 for x in margins) / len(rows),
            "historical_total_variation": {name: total_variation(hist, reference)
                                           for name, reference in historical.items()},
        }
    old_ratio = []
    for row in rows:
        for axis, key in (("V", "old_input_0"), ("H", "old_input_1")):
            old_value = float(row[key])
            if old_value:
                old_ratio.append(2 * float(row[f"k_{axis}"]) / old_value)
    result = {
        "run": run, "decisions": len(rows), "alpha": modes,
        "action_changed_count": sum(a != b for a, b in zip(action_v_1, action_v_2)),
        "action_changed_fraction": sum(a != b for a, b in zip(action_v_1, action_v_2)) / len(rows),
        "mean_absolute_Q_change": q_mean_abs_change,
        "alpha2_divided_by_exact_old_mapping": describe(old_ratio),
        "trace_sha256": hashlib.sha256(trace_path.read_bytes()).hexdigest(),
        "decision_csv": str(output_path),
    }
    return result


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    actual_hash = hashlib.sha256(MODEL_PATH.read_bytes()).hexdigest()
    if actual_hash != EXPECTED_SHA256:
        raise ValueError("2bin checkpoint has changed")
    torch.set_num_threads(1)
    with torch.serialization.safe_globals([DQN, nn.Linear, set]):
        model = torch.load(MODEL_PATH, map_location="cpu", weights_only=True)
    model.eval()
    historical = {name: load_historical_hist(path) for name, path in MACLIGHT_DETAIL.items()}
    results = {run: run_diagnostic(run, model, historical) for run in ("run1", "run2")}
    payload = {"checkpoint_sha256": actual_hash,
               "historical_H_action_histograms": historical,
               "comparison_note": "Historical MacLight scenarios have different routes, demand, blockage, cycle, and no warm-up; distribution distance is descriptive only.",
               "results": results}
    (OUTPUT_DIR / "summary.json").write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    for run, value in results.items():
        print(run, "changed", value["action_changed_fraction"],
              "hist alpha1", value["alpha"]["1"]["H_action_histogram"],
              "hist alpha2", value["alpha"]["2"]["H_action_histogram"])


if __name__ == "__main__":
    main()
