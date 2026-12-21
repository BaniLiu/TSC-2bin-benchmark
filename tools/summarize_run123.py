"""Summarize the Run1-Run3 frozen evaluations against the plan's primary variables."""

import csv
import json
from collections import defaultdict
from pathlib import Path
from statistics import mean, stdev


ROOT = Path(__file__).resolve().parents[1]
RUN_DIRS = {
    run: ROOT / f"artifacts/run{run}_eval_current_2bin_training_mapping"
    for run in (1, 2, 3)
}
POLICIES = ("PPO", "2bin", "Fixed-Time")
METRICS = (
    ("total_travel_time_veh_h", "TTT (veh·h)", "lower"),
    ("average_network_speed_kmh", "Speed (km/h)", "higher"),
    ("average_delay_s_per_inserted", "Delay (s/inserted)", "lower"),
    ("average_latent_demand_veh", "Latent demand (veh)", "lower"),
    ("throughput_veh_h", "Throughput (veh/h)", "higher"),
)


def format_mean_sd(values, places=2):
    return f"{mean(values):.{places}f} ± {stdev(values):.{places}f}"


def main():
    run_data = {}
    for run, folder in RUN_DIRS.items():
        metadata = json.loads((folder / "metadata.json").read_text(encoding="utf-8"))
        results = json.loads((folder / "results.json").read_text(encoding="utf-8"))
        expected_seeds = set(metadata["test_seeds"])
        if expected_seeds != set(range(1000, 1010)) or len(results) != 30:
            raise ValueError(f"Run{run}: incomplete seed set or result count")
        by_policy = defaultdict(dict)
        by_seed = defaultdict(set)
        for row in results:
            policy, seed = row["policy"], row["seed"]
            if policy not in POLICIES or seed in by_policy[policy]:
                raise ValueError(f"Run{run}: unexpected or duplicate result")
            if sum(row["action_counts"]) != 4800:
                raise ValueError(f"Run{run}: action count mismatch for {policy}, seed {seed}")
            by_policy[policy][seed] = row
            by_seed[seed].add(row["route_sha256"])
        if any(set(by_policy[policy]) != expected_seeds for policy in POLICIES):
            raise ValueError(f"Run{run}: missing policy/seed result")
        if any(len(hashes) != 1 for hashes in by_seed.values()):
            raise ValueError(f"Run{run}: controllers used different routes within a seed")
        run_data[run] = metadata, by_policy

    hashes = {metadata["twobin_checkpoint_sha256"] for metadata, _ in run_data.values()}
    if len(hashes) != 1:
        raise ValueError("Different 2bin checkpoints were used across runs")

    rows = []
    for run, (metadata, groups) in run_data.items():
        for policy in POLICIES:
            values = [groups[policy][seed] for seed in sorted(groups[policy])]
            record = {"run": run, "policy": policy}
            for key, _, _ in METRICS:
                record[f"{key}_mean"] = mean(row[key] for row in values)
                record[f"{key}_sd"] = stdev(row[key] for row in values)
            record["junction_collisions_total"] = sum(row["junction_collisions"] for row in values)
            record["collision_teleports_total"] = sum(row["collision_teleports"] for row in values)
            record["inserted_mean"] = mean(row["inserted"] for row in values)
            record["pending_mean"] = mean(row["pending"] for row in values)
            rows.append(record)

    csv_path = ROOT / "artifacts/run123_primary_response_comparison.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    lines = [
        "# Run1–Run3 primary response comparison",
        "",
        "Frozen PPO, 2bin and Fixed-Time were evaluated for 3600 s on the same ten test seeds (1000–1009) in each run. Each policy/seed made 4800 junction-level decisions. The 2bin checkpoint is the project-root `2bin_policy.pt` with SHA-256 `" + next(iter(hashes)) + "`; its state and action mapping follow Net_Gen (`[V,H]` edge densities in veh/km; raw action V seconds, converted to H for the executor). All policies use the common 12 s physical cycle with two 1 s all-red slots. Values below are mean ± sample standard deviation across seeds.",
        "",
        "| Run | Topology | H/V scheduled (veh/h) | Model | TTT (veh·h) ↓ | Speed (km/h) ↑ | Delay (s/inserted) ↓ | Latent demand (veh) ↓ | Throughput (veh/h) ↑ | Junction collisions (total) |",
        "|---|---|---:|---|---:|---:|---:|---:|---:|---:|",
    ]
    for run, (metadata, groups) in run_data.items():
        demand = metadata["demand_vph"]
        for policy in POLICIES:
            values = [groups[policy][seed] for seed in sorted(groups[policy])]
            cells = [format_mean_sd([row[key] for row in values], 3 if key == "average_latent_demand_veh" else 2)
                     for key, _, _ in METRICS]
            collisions = sum(row["junction_collisions"] for row in values)
            topology = metadata.get("topology", "T1")
            lines.append(f"| {run} | {topology} | {demand['H']}/{demand['V']} | {policy} | " +
                         " | ".join(cells) + f" | {collisions} |")
    lines += [
        "",
        "T2 has a 200 m central block in each axis; all other blocks remain 400 m. Run1 and Run2 use T1. All counts and metric definitions are recorded in each run's `metadata.json`. Collision counts are a diagnostic, not a primary response variable.",
        "",
        "## Admission and collision diagnostics",
        "",
        "| Run | Model | Scheduled/seed | Inserted/seed | Pending/seed | Completed/seed | Collision teleports, total |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    for run, (metadata, groups) in run_data.items():
        for policy in POLICIES:
            values = [groups[policy][seed] for seed in sorted(groups[policy])]
            lines.append(f"| {run} | {policy} | {sum(metadata['demand_vph'].values())} | " +
                         f"{mean(row['inserted'] for row in values):.1f} | " +
                         f"{mean(row['pending'] for row in values):.1f} | " +
                         f"{mean(row['completed'] for row in values):.1f} | " +
                         f"{sum(row['collision_teleports'] for row in values)} |")
    lines += [
        "",
        "Run2 has thousands of junction collisions and collision-induced teleports under every controller. Since teleports change subsequent vehicle movement, Run2's travel-time, speed and throughput comparison is descriptive under the configured collision behavior; it does not establish collision-safe controller performance. PPO also inserts fewer vehicles in Run2, which is reflected in its latent demand and pending count.",
        "",
        "## Training computation (unchanged across evaluation runs)",
        "",
        "| Model | Training wall time | Training GFLOPs |",
        "|---|---:|---:|",
    ]
    training = run_data[1][0]["training_computation"]
    for policy in POLICIES:
        entry = training[policy]
        wall = "not recorded" if entry["wall_time_s"] is None else f"{entry['wall_time_s']:.2f} s"
        gflops = "not recorded" if entry["training_gflops"] is None else f"{entry['training_gflops']:.2f}"
        if policy == "Fixed-Time":
            wall = gflops = "not applicable"
        lines.append(f"| {policy} | {wall} | {gflops} |")
    lines += [
        "",
        "The original 2bin training-time and GFLOP records are unavailable; no estimate is substituted. PPO's training wall time comes from the saved training log. Results are frozen-policy tests; no retraining occurred for Run2 or Run3.",
        "",
        "Detailed per-seed results and SUMO logs are in `run1_eval_current_2bin_training_mapping/`, `run2_eval_current_2bin_training_mapping/` and `run3_eval_current_2bin_training_mapping/` under `artifacts/`.",
        "",
    ]
    report_path = ROOT / "artifacts/run123_primary_response_comparison.md"
    report_path.write_text("\n".join(lines), encoding="utf-8")
    print(report_path)
    print(csv_path)


if __name__ == "__main__":
    main()
