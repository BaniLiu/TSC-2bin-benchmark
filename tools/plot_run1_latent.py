"""Plot Run1 latent demand from per-second, per-seed evaluation CSV files."""

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_RUN = ROOT / "artifacts/run1_eval_current_2bin_training_mapping"
POLICIES = ("PPO", "2bin", "Fixed-Time")
COLORS = {"PPO": "#3366cc", "2bin": "#d95f02", "Fixed-Time": "#238b45"}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, default=DEFAULT_RUN)
    args = parser.parse_args()
    run = args.run.resolve()
    results = json.loads((run / "results.json").read_text(encoding="utf-8"))
    metadata = json.loads((run / "metadata.json").read_text(encoding="utf-8"))
    horizon = int(metadata["horizon_s"])
    warmup = int(metadata.get("warmup_s", 0))
    seeds = set(metadata["test_seeds"])
    grouped = defaultdict(dict)
    for result in results:
        policy, seed = result["policy"], result["seed"]
        if policy not in POLICIES or seed in grouped[policy]:
            raise ValueError(f"Unexpected or duplicate result: {policy}, {seed}")
        path = Path(result["latent_series_csv"])
        with path.open(newline="", encoding="utf-8") as handle:
            rows = list(csv.DictReader(handle))
        times = [int(row["time_seconds"]) for row in rows]
        values = np.array([int(row["latent_demand_veh"]) for row in rows], dtype=float)
        actual_end = int(result.get("actual_end_s", horizon))
        if times != list(range(1, actual_end + 1)):
            raise ValueError(f"Incomplete time series: {path}")
        if not np.isclose(values[warmup:].mean(), result["average_latent_demand_veh"]):
            raise ValueError(f"Time-series mean differs from evaluation result: {path}")
        padded = np.full(horizon, np.nan)
        padded[:actual_end] = values
        grouped[policy][seed] = padded

    means = {}
    for policy in POLICIES:
        if set(grouped[policy]) != seeds:
            raise ValueError(f"Incomplete seed set for {policy}")
        samples = np.array([grouped[policy][seed] for seed in sorted(seeds)])
        counts = np.sum(np.isfinite(samples), axis=0)
        means[policy] = np.divide(np.nansum(samples, axis=0), counts,
                                  out=np.full(horizon, np.nan), where=counts > 0)

    csv_path = run / "latent_demand_mean_by_second.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(("time_seconds", *POLICIES))
        writer.writerows((t, *(means[p][t - 1] for p in POLICIES))
                         for t in range(1, horizon + 1))

    seconds = np.arange(1, horizon + 1)
    fig, axes = plt.subplots(3, 2, figsize=(14, 9), sharex=True,
                             sharey="col", layout="constrained")
    window = 60
    for row, policy in enumerate(POLICIES):
        y = means[policy]
        axes[row, 0].plot(seconds, y, color=COLORS[policy], linewidth=0.8)
        valid = np.isfinite(y)
        rolling_sum = np.convolve(np.nan_to_num(y), np.ones(window), mode="full")[:horizon]
        rolling_count = np.convolve(valid.astype(float), np.ones(window), mode="full")[:horizon]
        rolling = np.divide(rolling_sum, rolling_count,
                            out=np.full(horizon, np.nan), where=rolling_count > 0)
        axes[row, 1].plot(seconds, rolling,
                          color=COLORS[policy], linewidth=1.4)
        axes[row, 0].set_ylabel(f"{policy}\nvehicles")
    axes[0, 0].set_title("Per-second mean across available seeds")
    axes[0, 1].set_title("Trailing 60-second mean")
    for ax in axes.flat:
        ax.set_xlim(0, horizon)
        ax.set_ylim(bottom=0)
        ax.grid(alpha=0.25)
        if warmup:
            ax.axvspan(0, warmup, color="gray", alpha=0.12)
    for ax in axes[-1]:
        ax.set_xlabel("Simulation time (s)")
    fig.suptitle("Run1 latent demand by simulation time (warm-up shaded)")
    png_path = run / "latent_demand_over_time.png"
    fig.savefig(png_path, dpi=200)
    plt.close(fig)
    print(png_path)
    print(csv_path)


if __name__ == "__main__":
    main()
