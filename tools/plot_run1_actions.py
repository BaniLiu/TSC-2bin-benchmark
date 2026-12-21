"""Plot Run1 PPO/2bin action frequencies and per-intersection green splits."""

import argparse
import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


POLICIES = ("PPO", "2bin")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path, help="results.json from evaluate_run1.py")
    args = parser.parse_args()
    rows = json.loads(args.results.read_text(encoding="utf-8"))
    tls_ids = sorted({tid for row in rows for tid in row["action_counts_by_intersection"]}, key=int)
    if len(tls_ids) != 16 or {row["policy"] for row in rows} != set(POLICIES):
        parser.error("Expected PPO and 2bin results for the same 16 intersections")

    counts = {policy: {tid: np.zeros(11, dtype=int) for tid in tls_ids}
              for policy in POLICIES}
    for row in rows:
        policy = row["policy"]
        for tid in tls_ids:
            counts[policy][tid] += np.asarray(row["action_counts_by_intersection"][tid], dtype=int)
    for policy in POLICIES:
        totals = [sum(counts[policy][tid]) for tid in tls_ids]
        if len(set(totals)) != 1 or totals[0] != 300 * len([r for r in rows if r["policy"] == policy]):
            parser.error(f"Incomplete action counts for {policy}: {totals}")

    output = args.results.parent
    actions = np.arange(11)
    width = 0.39
    fig, ax = plt.subplots(figsize=(11, 5))
    with (output / "action_distribution.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(("policy", "H_green_s", "V_green_s", "count", "percentage"))
        for offset, policy in ((-width / 2, "PPO"), (width / 2, "2bin")):
            total = sum((counts[policy][tid] for tid in tls_ids), np.zeros(11, dtype=int))
            percentage = total / total.sum() * 100
            ax.bar(actions + offset, percentage, width, label=policy)
            for action, count, share in zip(actions, total, percentage):
                writer.writerow((policy, int(action), int(10 - action), int(count), f"{share:.4f}"))
    ax.set(xlabel="Action: H green seconds / V green seconds", ylabel="Share of decisions (%)",
           title="Run1 action distribution across 10 seeds (48,000 decisions per policy)")
    ax.set_xticks(actions, [f"{a}/{10-a}" for a in actions])
    ax.legend()
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(output / "action_distribution.png", dpi=170)
    plt.close(fig)

    split = {}
    with (output / "intersection_mean_splits.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(("policy", "intersection_id", "decisions", "mean_H_green_s", "mean_V_green_s"))
        for policy in POLICIES:
            for tid in tls_ids:
                count = counts[policy][tid]
                mean_h = float(np.dot(actions, count) / count.sum())
                mean_v = 10.0 - mean_h
                split[(policy, tid)] = (mean_h, mean_v)
                writer.writerow((policy, tid, int(count.sum()), f"{mean_h:.4f}", f"{mean_v:.4f}"))
    fig, axes = plt.subplots(1, 2, figsize=(11, 8), sharex=True, sharey=True)
    y = np.arange(len(tls_ids))
    for ax, policy in zip(axes, POLICIES):
        h = [split[(policy, tid)][0] for tid in tls_ids]
        v = [split[(policy, tid)][1] for tid in tls_ids]
        ax.barh(y, h, color="#3274a1", label="H green")
        ax.barh(y, v, left=h, color="#e1812c", label="V green")
        ax.set(title=policy, xlabel="Mean effective green time per 10 s (s)", xlim=(0, 10))
        ax.set_yticks(y, tls_ids)
        ax.invert_yaxis()
        ax.grid(axis="x", alpha=0.25)
        ax.set_axisbelow(True)
    axes[0].set_ylabel("Intersection ID")
    axes[1].legend(loc="lower right")
    fig.suptitle("Run1 mean H/V split by intersection across 10 seeds")
    fig.tight_layout()
    fig.savefig(output / "intersection_mean_splits.png", dpi=170)
    plt.close(fig)
    print(f"Saved action distribution and per-intersection split plots in {output}")


if __name__ == "__main__":
    main()
