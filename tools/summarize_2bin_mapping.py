"""Summarize paired Run1/Run2 density-mapping evaluations and decision traces."""

from collections import Counter, defaultdict
import csv
import json
from pathlib import Path
import statistics


ROOT = Path(__file__).resolve().parents[1] / "artifacts" / "2bin_mapping"
SEEDS = list(range(1000, 1010))
METRICS = (
    "total_travel_time_veh_h", "average_network_speed_kmh",
    "average_delay_s_per_analysis_vehicle", "average_latent_demand_veh",
    "throughput_veh_h", "completed_analysis", "inserted_analysis", "pending",
    "junction_collisions", "collision_teleports", "jam_teleports",
)


def percentile(values, p):
    values = sorted(values)
    index = (len(values) - 1) * p / 100
    low = int(index)
    frac = index - low
    return values[low] * (1 - frac) + values[min(low + 1, len(values) - 1)] * frac


def describe(values):
    return {"min": min(values), "mean": statistics.mean(values),
            "p50": percentile(values, 50), "p90": percentile(values, 90),
            "p99": percentile(values, 99), "max": max(values)}


def summarize(run):
    source = ROOT / f"{run}_raw"
    results = json.loads((source / "results.json").read_text(encoding="utf-8"))
    assert len(results) == 20
    by_pair = {(r["seed"], r["policy"]): r for r in results}
    for seed in SEEDS:
        b = by_pair[seed, "2bin"]
        f = by_pair[seed, "Fixed-Time"]
        assert b["route_sha256"] == f["route_sha256"], seed
    (ROOT / f"{run}_results.json").write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")

    trace = ROOT / f"state_action_trace_{run}.csv"
    rows = []
    with trace.open("w", newline="", encoding="utf-8") as out:
        writer = None
        for seed in SEEDS:
            with (source / "state_traces" / f"2bin_seed_{seed}.csv").open(newline="", encoding="utf-8") as handle:
                reader = csv.DictReader(handle)
                if writer is None:
                    writer = csv.DictWriter(out, fieldnames=reader.fieldnames)
                    writer.writeheader()
                for row in reader:
                    writer.writerow(row)
                    if int(row["time_s"]) >= 900:
                        rows.append(row)

    counts = Counter(int(r["H_green"]) for r in rows)
    old_counts = Counter(int(r["old_H_green"]) for r in rows)
    action_path = ROOT / f"{run}_action_distribution.csv"
    with action_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(("H_green", "V_green", "count", "percentage", "old_counterfactual_count", "old_counterfactual_percentage"))
        for action in range(11):
            writer.writerow((action, 10 - action, counts[action], 100 * counts[action] / len(rows),
                             old_counts[action], 100 * old_counts[action] / len(rows)))

    action_state = {}
    for action in range(11):
        selected = [r for r in rows if int(r["H_green"]) == action]
        action_state[str(action)] = {
            "count": len(selected),
            "mean_k_H": statistics.mean(float(r["k_H"]) for r in selected) if selected else None,
            "mean_k_V": statistics.mean(float(r["k_V"]) for r in selected) if selected else None,
            "mean_k_H_minus_k_V": statistics.mean(float(r["k_H"]) - float(r["k_V"]) for r in selected) if selected else None,
        }
    by_intersection = defaultdict(list)
    for row in rows:
        by_intersection[row["intersection_id"]].append(row)
    intersections = {
        tid: {"mean_H_green": statistics.mean(int(r["H_green"]) for r in selected),
              "mean_V_green": statistics.mean(int(r["V_green"]) for r in selected)}
        for tid, selected in by_intersection.items()
    }
    with (ROOT / f"{run}_intersection_split.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(("intersection_id", "mean_H_green_s", "mean_V_green_s"))
        for tid in sorted(intersections, key=int):
            writer.writerow((tid, intersections[tid]["mean_H_green"],
                             intersections[tid]["mean_V_green"]))
    # Consecutive runs are separate for each seed/intersection.
    sequences = defaultdict(list)
    for row in rows:
        sequences[(row["seed"], row["intersection_id"])].append(int(row["H_green"]))
    repeats = defaultdict(list)
    for sequence in sequences.values():
        last, length = None, 0
        for action in sequence + [None]:
            if action == last:
                length += 1
            else:
                if last is not None:
                    repeats[last].append(length)
                last, length = action, 1
    repeat_summary = {str(a): {"max_consecutive_decisions": max(v),
                                "mean_consecutive_decisions": statistics.mean(v),
                                "runs": len(v)} for a, v in repeats.items()}
    performance = {}
    for policy in ("2bin", "Fixed-Time"):
        selected = [by_pair[seed, policy] for seed in SEEDS]
        performance[policy] = {metric: statistics.mean(r[metric] for r in selected)
                               for metric in METRICS}
        performance[policy]["early_termination_count"] = sum(r["gridlock_detected"] for r in selected)
        performance[policy]["termination_reasons"] = dict(Counter(r["termination_reason"] for r in selected))
    return {
        "run": run, "analysis_decisions": len(rows),
        "route_hashes_paired": True,
        "state_range": {
            "k_H": describe([float(r["k_H"]) for r in rows]),
            "k_V": describe([float(r["k_V"]) for r in rows]),
            "old_input_0": describe([float(r["old_input_0"]) for r in rows]),
            "old_input_1": describe([float(r["old_input_1"]) for r in rows]),
        },
        "actions_H_green": dict(sorted(counts.items())),
        "old_counterfactual_actions_H_green": dict(sorted(old_counts.items())),
        "counterfactual_action_changed_count": sum(r["H_green"] != r["old_H_green"] for r in rows),
        "action_state": action_state,
        "by_intersection": intersections,
        "repeat_summary": repeat_summary,
        "performance_mean_across_seeds": performance,
    }


if __name__ == "__main__":
    summary = {run: summarize(run) for run in ("run1", "run2")}
    (ROOT / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({r: {"decisions": s["analysis_decisions"],
                          "state_range": s["state_range"],
                          "actions": s["actions_H_green"],
                          "performance": s["performance_mean_across_seeds"]}
                      for r, s in summary.items()}, indent=2))
