"""Per-second evaluation time series, following MacLight-benchmark test_models.py.

MacLight records one CSV row per simulated second per evaluation
(``MetricsTracker.record_time_step``), writes ``<algo>_..._seed_<s>.csv`` under
``time_series/``, then a mean/min/max-over-seeds CSV and PNG per algorithm with
a y-axis unified across algorithms. This module keeps that layout with two
differences required for TSC-2bin:

* every row carries ``is_warmup`` (1 for t <= warm-up) and the full horizon is
  kept for inspection, but **all aggregates, plots and cross-checks use
  post-warm-up rows only**;
* window-level columns (``*_analysis_cum``, ``throughput_60s_veh_h``) never
  include warm-up seconds (the rolling throughput is blank until a full 60 s
  post-warm-up window exists), and ``check_against_summary`` verifies that the
  post-warm-up rows reproduce the scalar results.

Regenerate aggregates/plots for an existing output directory with
``python -m common.time_series <evaluation output dir>``.
"""

from collections import deque
import csv
import json
import math
from pathlib import Path
import sys

COLUMNS = (
    "policy", "seed", "time_s", "is_warmup",
    "N_des", "N_in", "N_out", "new_departed", "new_arrived",
    "latent_demand_veh", "active_vehicles", "halting_vehicles",
    "mean_speed_kmh", "delay_step_s", "throughput_60s_veh_h",
    "mean_H_green_s", "collisions_step", "teleports_step",
    "TTT_analysis_cum_veh_h", "N_in_analysis_cum", "N_out_analysis_cum",
)
# Aggregated over seeds (post-warm-up only) and plotted.
AGGREGATE_METRICS = ("latent_demand_veh", "throughput_60s_veh_h", "mean_speed_kmh",
                     "active_vehicles", "halting_vehicles", "mean_H_green_s")
PLOT_LABELS = {
    "latent_demand_veh": "latent demand (veh)",
    "throughput_60s_veh_h": "throughput, 60 s window (veh/h)",
    "mean_speed_kmh": "mean speed (km/h)",
    "active_vehicles": "vehicles in network",
    "halting_vehicles": "halting vehicles (<0.1 m/s)",
    "mean_H_green_s": "mean H green (s per cycle)",
}
# Plotted subset (2026-12-04): demand-pressure indicators only. The aggregate CSVs
# keep every AGGREGATE_METRICS column for later inspection.
PLOT_METRICS = ("latent_demand_veh", "throughput_60s_veh_h", "mean_speed_kmh")
THROUGHPUT_WINDOW_S = 60
HALTING_SPEED_MPS = 0.1


class TimeSeriesRecorder:
    """Build one row per simulated second; call ``record`` after simulationStep."""

    def __init__(self, policy, seed, warmup_s, green_cycle_s):
        self.policy, self.seed, self.warmup_s = policy, seed, int(warmup_s)
        self.green_cycle_s = green_cycle_s
        self.rows = []
        self.ttt_vehicle_seconds = 0
        self.n_in_analysis = self.n_out_analysis = 0
        self.arrivals = deque()  # (time, arrivals) inside the current window

    def record(self, time_s, scheduled_so_far, inserted, completed, departed, arrived,
               latent, speeds_mps, free_flow_mps, actions, collisions_step, teleports_step):
        warmup = time_s <= self.warmup_s
        active = len(speeds_mps)
        if not warmup:
            self.ttt_vehicle_seconds += active
            self.n_in_analysis += departed
            self.n_out_analysis += arrived
        # Rolling throughput; after warm-up the window never reaches back into it.
        window_start = max(time_s - THROUGHPUT_WINDOW_S, 0 if warmup else self.warmup_s)
        self.arrivals.append((time_s, arrived))
        while self.arrivals and self.arrivals[0][0] <= window_start:
            self.arrivals.popleft()
        window_length = time_s - window_start
        # A full 60 s window is required after warm-up; the first 59 post-warm-up
        # seconds are left blank instead of extrapolating a 1-59 s window.
        throughput = ("" if not warmup and window_length < THROUGHPUT_WINDOW_S else
                      round(sum(a for _, a in self.arrivals) * 3600.0 / window_length, 3))
        unit = self.green_cycle_s / 10.0
        self.rows.append({
            "policy": self.policy, "seed": self.seed, "time_s": time_s, "is_warmup": int(warmup),
            "N_des": scheduled_so_far, "N_in": inserted, "N_out": completed,
            "new_departed": departed, "new_arrived": arrived,
            "latent_demand_veh": latent, "active_vehicles": active,
            "halting_vehicles": sum(v < HALTING_SPEED_MPS for v in speeds_mps),
            "mean_speed_kmh": round(3.6 * sum(speeds_mps) / active, 4) if active else "",
            "delay_step_s": round(sum(max(0.0, 1.0 - v / free_flow_mps) for v in speeds_mps), 4),
            "throughput_60s_veh_h": throughput,
            "mean_H_green_s": round(sum(actions) / len(actions) * unit, 4),
            "collisions_step": collisions_step, "teleports_step": teleports_step,
            "TTT_analysis_cum_veh_h": self.ttt_vehicle_seconds / 3600.0,
            "N_in_analysis_cum": self.n_in_analysis, "N_out_analysis_cum": self.n_out_analysis,
        })

    def write(self, output_dir):
        path = Path(output_dir) / "time_series" / f"{self.policy}_seed_{self.seed}.csv"
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=COLUMNS)
            writer.writeheader()
            writer.writerows(self.rows)
        return path


def read_rows(path):
    with Path(path).open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def _float(value):
    return None if value in ("", None) else float(value)


def check_against_summary(path, summary, tolerance=1e-6):
    """Recompute window metrics from post-warm-up rows and compare to results.json."""
    rows = [r for r in read_rows(path) if r["is_warmup"] == "0"]
    seconds = len(rows)
    vehicle_seconds = sum(int(r["active_vehicles"]) for r in rows)
    recomputed = {
        "analysis_seconds": seconds,
        "total_travel_time_veh_h": vehicle_seconds / 3600.0,
        "inserted_analysis": sum(int(r["new_departed"]) for r in rows),
        "completed_analysis": sum(int(r["new_arrived"]) for r in rows),
        "average_latent_demand_veh": sum(int(r["latent_demand_veh"]) for r in rows) / max(1, seconds),
        "throughput_veh_h": sum(int(r["new_arrived"]) for r in rows) * 3600.0 / max(1, seconds),
        "average_network_accumulation_veh": vehicle_seconds / max(1, seconds),
    }
    mismatches = {key: (value, summary[key]) for key, value in recomputed.items()
                  if not math.isclose(value, summary[key], rel_tol=tolerance, abs_tol=tolerance)}
    if rows and not math.isclose(float(rows[-1]["TTT_analysis_cum_veh_h"]),
                                 summary["total_travel_time_veh_h"], abs_tol=1e-9):
        mismatches["TTT_analysis_cum_veh_h"] = (rows[-1]["TTT_analysis_cum_veh_h"],
                                                summary["total_travel_time_veh_h"])
    return {"status": "ok" if not mismatches else "mismatch",
            "post_warmup_rows": seconds, "mismatches": mismatches}


def _seed_files(series_dir):
    return [p for p in sorted(Path(series_dir).glob("*_seed_*.csv"))
            if not p.name.endswith("_seed_mean_minmax_post_warmup.csv")]


def aggregate(output_dir, plots=True):
    """Mean/min/max over seeds per policy, post-warm-up rows only; unified-y plots."""
    series_dir = Path(output_dir) / "time_series"
    by_policy = {}
    for path in _seed_files(series_dir):
        rows = [r for r in read_rows(path) if r["is_warmup"] == "0"]
        if rows:
            by_policy.setdefault(rows[0]["policy"], []).append(rows)
    outputs = _write_aggregates(series_dir, by_policy)
    if plots and outputs:
        _plot(series_dir, outputs)
    return {policy: str(path) for policy, (path, _) in outputs.items()}


def _write_aggregates(series_dir, by_policy):
    outputs = {}
    for policy, runs in by_policy.items():
        table = {}
        for rows in runs:
            for row in rows:
                cell = table.setdefault(int(row["time_s"]), {m: [] for m in AGGREGATE_METRICS})
                for metric in AGGREGATE_METRICS:
                    value = _float(row[metric])
                    if value is not None:
                        cell[metric].append(value)
        out_rows = []
        for time_s in sorted(table):
            out = {"time_s": time_s, "n_seeds": len(runs)}
            for metric, values in table[time_s].items():
                out[f"{metric}_mean"] = sum(values) / len(values) if values else ""
                out[f"{metric}_min"] = min(values) if values else ""
                out[f"{metric}_max"] = max(values) if values else ""
            out_rows.append(out)
        path = series_dir / f"{policy}_seed_mean_minmax_post_warmup.csv"
        with path.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(out_rows[0]))
            writer.writeheader()
            writer.writerows(out_rows)
        outputs[policy] = (path, out_rows)
    return outputs


# Fixed colours so a policy looks the same in every combined figure.
POLICY_COLORS = {"2bin": "C0", "PPO-4000": "C1", "PPO-8000": "C2", "PPO": "C1",
                 "Proportional": "C4", "Back-Pressure": "C3", "Fixed-Time": "C7"}
POLICY_ORDER = ["2bin", "PPO-4000", "PPO-8000", "PPO", "Proportional", "Back-Pressure", "Fixed-Time"]


def _policy_label(policy, metadata):
    if policy != "PPO":
        return policy
    demand = ((metadata.get("ppo_checkpoint") or {}).get("train_demand_vph") or {})
    return f"PPO-{sum(demand.values())}" if demand else "PPO"


def combine(output_dirs, destination, plots=True):
    """Pool per-seed time series of several evaluation directories of ONE scenario
    (e.g. a 2bin/FT/PPO run plus a later Proportional/Back-Pressure run) and plot all
    policies together. Refuses mixed scenarios, mismatched routes, or a policy that
    appears in two directories."""
    destination = Path(destination)
    series_out = destination / "time_series"
    series_out.mkdir(parents=True, exist_ok=True)
    by_policy, scenario, routes, profile, source = {}, None, {}, None, {}
    for directory in map(Path, output_dirs):
        metadata = json.loads((directory / "metadata.json").read_text(encoding="utf-8"))
        if scenario is None:
            scenario, profile = metadata.get("scenario"), metadata.get("demand_profile_vph")
        elif metadata.get("scenario") != scenario:
            raise ValueError(f"{directory}: scenario {metadata.get('scenario')} != {scenario}")
        for row in json.loads((directory / "results.json").read_text(encoding="utf-8")):
            if routes.setdefault(row["seed"], row["route_sha256"]) != row["route_sha256"]:
                raise ValueError(f"{directory}: route of seed {row['seed']} differs between directories")
        for path in _seed_files(directory / "time_series"):
            rows = [r for r in read_rows(path) if r["is_warmup"] == "0"]
            if not rows:
                continue
            label = _policy_label(rows[0]["policy"], metadata)
            if source.setdefault(label, directory) != directory:
                raise ValueError(f"{label} appears in both {source[label]} and {directory}")
            by_policy.setdefault(label, []).append(rows)
    by_policy = {p: by_policy[p] for p in sorted(by_policy, key=lambda p: (
        POLICY_ORDER.index(p) if p in POLICY_ORDER else len(POLICY_ORDER), p))}
    outputs = _write_aggregates(series_out, by_policy)
    if plots and outputs:
        _plot(series_out, outputs, title_prefix=f"{scenario}: ", shade=_surge_windows(profile))
    (destination / "sources.json").write_text(json.dumps(
        {"scenario": scenario, "sources": {p: str(d) for p, d in source.items()},
         "seeds": sorted(routes)}, indent=2), encoding="utf-8")
    return {policy: str(path) for policy, (path, _) in outputs.items()}


def _surge_windows(profile):
    """Time windows where an axis runs above its lowest rate (Run0 surge)."""
    windows = []
    for segments in (profile or {}).values():
        base = min(s["vph"] for s in segments)
        windows += [(s["begin_s"], s["end_s"]) for s in segments if s["vph"] > base]
    return windows


def _plot(series_dir, outputs, title_prefix="", shade=()):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception as exc:  # plots are optional; CSVs are the record
        print(f"[warning] time-series plots skipped: {exc}")
        return
    metrics = [m for m in PLOT_METRICS
               if any(r.get(f"{m}_max") != "" for _, rows in outputs.values() for r in rows)]
    ymax = {}
    for metric in metrics:
        values = [r[f"{metric}_max"] for _, rows in outputs.values() for r in rows if r[f"{metric}_max"] != ""]
        ymax[metric] = max(max(values) * 1.05, 1.0)

    def draw(axes, policy, rows, band):
        x = [r["time_s"] for r in rows]
        for ax, metric in zip(axes, metrics):
            mean = [math.nan if r[f"{metric}_mean"] == "" else r[f"{metric}_mean"] for r in rows]
            ax.plot(x, mean, linewidth=1.2, label=f"{policy} mean", color=POLICY_COLORS.get(policy))
            if band:
                lo = [math.nan if r[f"{metric}_min"] == "" else r[f"{metric}_min"] for r in rows]
                hi = [math.nan if r[f"{metric}_max"] == "" else r[f"{metric}_max"] for r in rows]
                ax.fill_between(x, lo, hi, alpha=0.22, label=f"{policy} min-max",
                                color=POLICY_COLORS.get(policy))
            ax.set_ylabel(PLOT_LABELS[metric], fontsize=8)
            ax.set_ylim(0, ymax[metric])
            ax.grid(True, alpha=0.25)

    def figure(title, path, items, band):
        fig, axes = plt.subplots(len(metrics), 1, figsize=(10, 2.0 * len(metrics)), sharex=True)
        axes = list(axes) if len(metrics) > 1 else [axes]
        for policy, rows in items:
            draw(axes, policy, rows, band)
        for begin, end in shade:
            for ax in axes:
                ax.axvspan(begin, end, color="0.85", alpha=0.5, zorder=0, linewidth=0)
        axes[0].legend(loc="best", fontsize=8)
        axes[-1].set_xlabel("simulation time (s), post-warm-up only")
        fig.suptitle(title)
        fig.tight_layout(rect=(0, 0, 1, 0.97))
        fig.savefig(path, dpi=150)
        plt.close(fig)

    for policy, (path, rows) in outputs.items():
        figure(f"{title_prefix}{policy}: mean/min/max over {rows[0]['n_seeds']} seeds (post-warm-up)",
               path.with_suffix(".png"), [(policy, rows)], band=True)
    figure(f"{title_prefix}policy comparison: seed means (post-warm-up)"
           + (" — shaded: surge" if shade else ""), series_dir / "comparison_post_warmup.png",
           [(policy, rows) for policy, (_, rows) in outputs.items()], band=False)


if __name__ == "__main__":
    args = sys.argv[1:]
    if len(args) == 1:
        print(json.dumps(aggregate(args[0]), indent=2))
    elif len(args) >= 4 and args[0] == "--combine" and "--output" in args:
        i = args.index("--output")
        dirs, out = args[1:i] + args[i + 2:], args[i + 1]
        print(json.dumps(combine(dirs, out), indent=2))
    else:
        sys.exit("usage: python -m common.time_series <evaluation output dir>\n"
                 "       python -m common.time_series --combine <dir> [<dir> ...] --output <dest dir>")
