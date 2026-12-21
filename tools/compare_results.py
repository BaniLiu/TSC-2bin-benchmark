"""Summarise evaluate_run1.py outputs across scenarios and policies.

Usage:
    python tools/compare_results.py artifacts/eval_run1 artifacts/eval_run2 --output artifacts/compare_run1_run2

Writes summary.csv / summary.md (mean, sample SD over seeds, and the paired
difference to Fixed-Time on the same seeds) and summary.png (bar chart with
seed SD). All metrics come from results.json, i.e. the post-warm-up window.
"""

import argparse
import csv
import json
import math
from pathlib import Path
import statistics as st

METRICS = [  # key, label, direction
    ("total_travel_time_veh_h", "TTT (veh·h)", "lower"),
    ("average_network_speed_kmh", "Speed (km/h)", "higher"),
    ("average_delay_s_per_analysis_vehicle", "Delay (s/veh)", "lower"),
    ("average_latent_demand_veh", "Latent demand (veh)", "lower"),
    ("throughput_veh_h", "Throughput (veh/h)", "higher"),
    ("junction_collisions", "Junction collisions", "lower"),
]
POLICY_ORDER = ["2bin", "PPO", "PPO-4000", "PPO-8000", "Proportional", "Back-Pressure", "Fixed-Time"]


def policy_label(policy, meta):
    """Name a PPO by its training demand (PPO-4000, PPO-8000) so several PPOs can be compared."""
    if policy != "PPO":
        return policy
    demand = (meta.get("ppo_checkpoint") or {}).get("train_demand_vph") or {"H": 2000, "V": 2000}
    return f"PPO-{sum(demand.values())}"


def order_key(policy):
    return POLICY_ORDER.index(policy) if policy in POLICY_ORDER else len(POLICY_ORDER)
BASELINE = "Fixed-Time"


def load(directory):
    directory = Path(directory)
    meta = json.loads((directory / "metadata.json").read_text(encoding="utf-8"))
    results = json.loads((directory / "results.json").read_text(encoding="utf-8"))
    bad = [(r["policy"], r["seed"]) for r in results
           if r.get("time_series_check", {}).get("status", "ok") != "ok"]
    if bad:
        print(f"[warning] {directory}: time-series check failed for {bad}")
    early = [(r["policy"], r["seed"]) for r in results if r.get("termination_reason") != "planned_horizon"]
    if early:
        print(f"[warning] {directory}: early termination (gridlock) for {early}")
    return meta.get("scenario", directory.name), meta, results


def summarise(scenario, results):
    rows = []
    policies = sorted({r["policy"] for r in results},
                      key=order_key)
    by = {(r["policy"], r["seed"]): r for r in results}
    for policy in policies:
        seeds = sorted(s for p, s in by if p == policy)
        for key, label, direction in METRICS:
            values = [by[(policy, s)][key] for s in seeds]
            row = {"scenario": scenario, "policy": policy, "metric": label, "n_seeds": len(values),
                   "mean": st.mean(values), "sd": st.stdev(values) if len(values) > 1 else 0.0}
            paired = [s for s in seeds if (BASELINE, s) in by]
            if policy != BASELINE and paired:
                diffs = [by[(policy, s)][key] - by[(BASELINE, s)][key] for s in paired]
                base = st.mean(by[(BASELINE, s)][key] for s in paired)
                row["diff_vs_FT_mean"] = st.mean(diffs)
                row["diff_vs_FT_sd"] = st.stdev(diffs) if len(diffs) > 1 else 0.0
                row["diff_vs_FT_pct"] = 100 * st.mean(diffs) / base if base else None
                row["better_than_FT_seeds"] = (
                    f"{sum((d < 0) if direction == 'lower' else (d > 0) for d in diffs)}/{len(diffs)}")
            rows.append(row)
    return rows


def fmt(value, digits=2):
    return "" if value is None or value == "" else f"{value:.{digits}f}"


def write(rows, metas, output):
    output.mkdir(parents=True, exist_ok=True)
    fields = ["scenario", "policy", "metric", "n_seeds", "mean", "sd",
              "diff_vs_FT_mean", "diff_vs_FT_sd", "diff_vs_FT_pct", "better_than_FT_seeds"]
    with (output / "summary.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    lines = ["# Policy comparison (post-warm-up window)", ""]
    for scenario, meta in metas.items():
        ppo = meta.get("ppo_checkpoint") or {}
        profile = meta.get("demand_profile_vph")
        demand = (" / ".join(f"{axis}: " + ", ".join(f"{int(x['begin_s'])}-{int(x['end_s'])} s {x['vph']}"
                                                     for x in segs) for axis, segs in profile.items())
                  + " veh/h" if profile else meta["demand_vph"])
        lines.append(f"- **{scenario}**: demand {demand}, horizon {meta['horizon_s']} s, "
                     f"warm-up {meta['warmup_s']} s, seeds {meta['test_seeds']}; "
                     f"Fixed-Time {meta['fixed_time']['green_cycle_s']} s cycle; "
                     + "; ".join(f"{label}: episode {info.get('episode', 'n/a')}, model seed "
                                 f"{info.get('model_seed', 'n/a')} ({info.get('checkpoint', 'legacy')})"
                                 + (" [OUT OF CONTRACT: trained at "
                                    f"{(info.get('signal_contract') or {}).get('green_cycle_s')} s cycle]"
                                    if info.get("out_of_contract") else "")
                                 for label, info in meta.get("_ppo_infos", {}).items()))
    lines += ["", "Δ = paired difference to Fixed-Time on the same seeds (mean ± SD); "
              "'better' counts seeds where the policy beats Fixed-Time.", ""]
    for scenario in metas:
        lines += [f"## {scenario}", "", "| Metric | Policy | Mean ± SD | Δ vs Fixed-Time | Δ % | Better |",
                  "|---|---|---:|---:|---:|---:|"]
        for row in (r for r in rows if r["scenario"] == scenario):
            delta = ("" if "diff_vs_FT_mean" not in row else
                     f"{fmt(row['diff_vs_FT_mean'])} ± {fmt(row['diff_vs_FT_sd'])}")
            lines.append(f"| {row['metric']} | {row['policy']} | {fmt(row['mean'])} ± {fmt(row['sd'])} | "
                         f"{delta} | {fmt(row.get('diff_vs_FT_pct'), 1)} | {row.get('better_than_FT_seeds', '')} |")
        lines.append("")
    (output / "summary.md").write_text("\n".join(lines), encoding="utf-8")


def green_rows(scenario, results):
    """Per policy: seed means of the green-time pattern statistics (post-warm-up)."""
    out = []
    for policy in sorted({r["policy"] for r in results},
                         key=order_key):
        greens = [r["green_time"] for r in results if r["policy"] == policy and r.get("green_time")]
        if not greens:
            continue
        mean = lambda k: st.mean(g[k] for g in greens if g[k] is not None)
        dist = {}
        for g in greens:
            for k, v in g["H_green_s_distribution"].items():
                dist[k] = dist.get(k, 0) + v / len(greens)
        per_tls = {}
        for g in greens:
            for tid, t in g["per_tls"].items():
                per_tls.setdefault(tid, []).append(t["H_share"])
        out.append({"scenario": scenario, "policy": policy, "n_seeds": len(greens),
                    "green_cycle_s": greens[0]["green_cycle_s"],
                    "demand_H_share": greens[0]["demand_H_share"],
                    "H_green_share": mean("network_H_green_share"),
                    "tls_H_share_min": mean("tls_H_share_min"), "tls_H_share_max": mean("tls_H_share_max"),
                    "mean_H_green_s_per_cycle": mean("mean_H_green_s_per_cycle"),
                    "extreme_share": mean("extreme_share"), "split_change_rate": mean("split_change_rate"),
                    "H_green_s_distribution": dist,
                    "tls_H_share": {tid: st.mean(v) for tid, v in per_tls.items()}})
    return out


def write_green(grows, output):
    fields = ["scenario", "policy", "n_seeds", "green_cycle_s", "demand_H_share", "H_green_share",
              "tls_H_share_min", "tls_H_share_max", "mean_H_green_s_per_cycle", "extreme_share",
              "split_change_rate"]
    with (output / "green_time_summary.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields + ["H_green_s_distribution"])
        writer.writeheader()
        for g in grows:
            writer.writerow({**{k: g[k] for k in fields},
                             "H_green_s_distribution": json.dumps({k: round(v, 4) for k, v in g["H_green_s_distribution"].items()})})
    lines = ["", "## Green time / action pattern (post-warm-up, seed means)", "",
             "H share = H green / (H + V green) actually served; TLS range = lowest-highest intersection; "
             "extreme = decisions giving the whole cycle to one axis; change rate = share of consecutive "
             "decisions at a TLS that change the split.", "",
             "| Scenario | Policy | Demand H share | Served H share | TLS H share range | Mean H green (s/cycle) | Extreme | Split change rate | Most used H green (s) |",
             "|---|---|---:|---:|---|---:|---:|---:|---|"]
    for g in grows:
        top = sorted(g["H_green_s_distribution"].items(), key=lambda kv: -kv[1])[:3]
        lines.append(f"| {g['scenario']} | {g['policy']} | {fmt(g['demand_H_share'])} | {fmt(g['H_green_share'])} | "
                     f"{fmt(g['tls_H_share_min'])}–{fmt(g['tls_H_share_max'])} | {fmt(g['mean_H_green_s_per_cycle'])} | "
                     f"{fmt(100 * g['extreme_share'], 1)}% | {fmt(100 * g['split_change_rate'], 1)}% | "
                     + ", ".join(f"{k} s ({100 * v:.0f}%)" for k, v in top) + " |")
    with (output / "summary.md").open("a", encoding="utf-8") as handle:
        handle.write("\n".join(lines) + "\n")


def plot_green(grows, metas, output):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception as exc:
        print(f"[warning] green-time plots skipped: {exc}")
        return
    scenarios = list(metas)
    policies = [p for p in POLICY_ORDER if any(g["policy"] == p for g in grows)]
    # 1) distribution of chosen H green seconds per cycle
    fig, axes = plt.subplots(len(scenarios), 1, figsize=(10, 2.6 * len(scenarios)), squeeze=False)
    cycles = sorted({g["green_cycle_s"] for g in grows})
    for i, scenario in enumerate(scenarios):
        ax = axes[i][0]
        cycle = next((g["green_cycle_s"] for g in grows if g["scenario"] == scenario), cycles[0])
        unit = cycle / 10                       # spacing of the 11 possible H green values
        width = 0.8 * unit / max(1, len(policies))
        for j, policy in enumerate(policies):
            g = next((g for g in grows if g["scenario"] == scenario and g["policy"] == policy), None)
            if g is None:
                continue
            keys = sorted(int(k) for k in g["H_green_s_distribution"])
            ax.bar([k + (j - (len(policies) - 1) / 2) * width for k in keys],
                   [100 * g["H_green_s_distribution"][str(k)] for k in keys], width=width,
                   label=f"{policy} (H share {g['H_green_share']:.2f})", color=f"C{order_key(policy) % 10}")
        demand_share = metas[scenario]["demand_vph"]["H"] / sum(metas[scenario]["demand_vph"].values())
        ax.set_title(f"{scenario}  (demand H share {demand_share:.2f})", fontsize=9)
        ax.set_ylabel("% of decisions", fontsize=8)
        ax.set_xticks([unit * k for k in range(11)])
        ax.grid(True, axis="y", alpha=0.25)
        ax.legend(fontsize=7, loc="upper left")
    label_cycle = cycles[0] if len(cycles) == 1 else "/".join(str(c) for c in cycles)
    axes[-1][0].set_xlabel(f"H green seconds chosen per {label_cycle} s cycle (V = cycle − H)")
    fig.tight_layout()
    fig.savefig(output / "green_time_distribution.png", dpi=150)
    plt.close(fig)
    # 2) spatial pattern: H green share of each intersection
    fig, axes = plt.subplots(len(scenarios), len(policies), figsize=(3.2 * len(policies), 3.0 * len(scenarios)),
                             squeeze=False)
    for i, scenario in enumerate(scenarios):
        xy = metas[scenario].get("tls_xy") or {}
        for j, policy in enumerate(policies):
            ax = axes[i][j]
            g = next((g for g in grows if g["scenario"] == scenario and g["policy"] == policy), None)
            if g is None or not xy:
                ax.axis("off")
                continue
            tids = [t for t in g["tls_H_share"] if t in xy]
            sc = ax.scatter([xy[t][0] for t in tids], [xy[t][1] for t in tids],
                            c=[g["tls_H_share"][t] for t in tids], cmap="coolwarm", vmin=0, vmax=1, s=420,
                            marker="s")
            for t in tids:
                ax.annotate(f"{g['tls_H_share'][t]:.2f}", xy[t], ha="center", va="center", fontsize=7)
            ax.set_xticks([]); ax.set_yticks([])
            ax.set_aspect("equal"); ax.margins(0.15)
            if i == 0:
                ax.set_title(policy, fontsize=9)
            if j == 0:
                ax.set_ylabel(scenario, fontsize=7)
    fig.colorbar(sc, ax=axes, shrink=0.6, label="H green share (red = more H, blue = more V)")
    fig.savefig(output / "green_time_spatial.png", dpi=150)
    plt.close(fig)


def plot(rows, scenarios, output):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception as exc:
        print(f"[warning] summary plot skipped: {exc}")
        return
    metrics = [m for m in METRICS if m[0] != "average_latent_demand_veh"]
    fig, axes = plt.subplots(len(scenarios), len(metrics), figsize=(3.2 * len(metrics), 3.0 * len(scenarios)),
                             squeeze=False)
    for i, scenario in enumerate(scenarios):
        for j, (_, label, direction) in enumerate(metrics):
            ax = axes[i][j]
            data = [r for r in rows if r["scenario"] == scenario and r["metric"] == label]
            ax.bar([r["policy"] for r in data], [r["mean"] for r in data],
                   yerr=[r["sd"] for r in data], capsize=3, color=[f"C{order_key(r['policy']) % 10}" for r in data])
            ax.set_title(f"{label} ({direction} better)" if i == 0 else label, fontsize=9)
            if j == 0:
                ax.set_ylabel(scenario, fontsize=8)
            ax.tick_params(labelsize=8)
            ax.grid(True, axis="y", alpha=0.25)
    fig.suptitle("Post-warm-up means ± seed SD")
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    fig.savefig(output / "summary.png", dpi=150)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("dirs", nargs="+", type=Path, help="evaluate_run1.py output directories")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    # Several output directories may hold the same scenario (e.g. a second PPO
    # evaluated later); their results are merged after checking the routes match.
    merged, metas, routes = {}, {}, {}
    for directory in args.dirs:
        scenario, meta, results = load(directory)
        metas.setdefault(scenario, meta)
        if any(r["policy"] == "PPO" for r in results):
            metas[scenario].setdefault("_ppo_infos", {})[policy_label("PPO", meta)] = meta.get("ppo_checkpoint") or {}
        for r in results:
            r = dict(r, policy=policy_label(r["policy"], meta))
            key = (r["policy"], r["seed"])
            if key in {(x["policy"], x["seed"]) for x in merged.get(scenario, [])}:
                raise SystemExit(f"{scenario}: {key} appears in more than one directory")
            known = routes.setdefault(scenario, {}).setdefault(r["seed"], r["route_sha256"])
            if known != r["route_sha256"]:
                raise SystemExit(f"{scenario}: seed {r['seed']} routes differ between directories ({directory})")
            merged.setdefault(scenario, []).append(r)
        if metas[scenario] is not meta:
            print(f"[info] {directory}: merged into {scenario} (routes verified seed by seed)")
    rows, grows = [], []
    for scenario, results in merged.items():
        rows += summarise(scenario, results)
        grows += green_rows(scenario, results)
    write(rows, metas, args.output)
    plot(rows, list(metas), args.output)
    if grows:
        write_green(grows, args.output)
        plot_green(grows, metas, args.output)
    print((args.output / "summary.md").read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
