"""Green-time / action-pattern statistics for frozen-policy evaluations.

Counts only the post-warm-up window, like every other evaluation metric.

* served green: every simulated second, the physical phase actually shown at
  each TLS (H or V green; all-red seconds, if a clearance contract is used,
  are counted separately) -> exact H/V green seconds and H share;
* decisions: the H green seconds chosen at each decision boundary, written per
  TLS to ``green_time/<policy>_seed_<seed>.csv`` for later inspection;
* pattern summaries: H share of green vs H share of demand, distribution of
  chosen H green, share of "all green to one axis" decisions, and how often a
  TLS changes its split between consecutive decisions.
"""

import csv
from pathlib import Path
import statistics as st


class GreenTimeRecorder:
    def __init__(self, policy, seed, ids, warmup_s, demand_vph, h_phase, v_phase):
        self.policy, self.seed, self.ids = policy, seed, list(ids)
        self.warmup_s = int(warmup_s)
        total = sum(demand_vph.values())
        self.demand_h_share = demand_vph["H"] / total if total else None
        self.h_phase, self.v_phase = h_phase, v_phase
        self.served = {tid: {"H": 0, "V": 0, "other": 0} for tid in self.ids}
        self.decisions = []          # (time_s, [H green s per TLS], green cycle s)

    def on_decision(self, second, actions, executor):
        if second >= self.warmup_s:
            self.decisions.append((second, [executor.split_seconds(a)["H"] for a in actions],
                                   executor.green_cycle_s))

    def on_step(self, second, executor):
        """Call after executor.before_step(); records the phase shown during this second."""
        if second < self.warmup_s:
            return
        for tid in self.ids:
            phase = executor.phase_by_id[tid]
            key = "H" if phase == self.h_phase else "V" if phase == self.v_phase else "other"
            self.served[tid][key] += 1

    def summary(self):
        per_tls = {}
        for i, tid in enumerate(self.ids):
            served = self.served[tid]
            green = served["H"] + served["V"]
            chosen = [row[1][i] for row in self.decisions]
            cycle = self.decisions[0][2] if self.decisions else 10
            changes = sum(a != b for a, b in zip(chosen, chosen[1:]))
            per_tls[tid] = {
                "H_green_s": served["H"], "V_green_s": served["V"], "other_s": served["other"],
                "H_share": served["H"] / green if green else None,
                "mean_H_green_s_per_cycle": st.mean(chosen) if chosen else None,
                "extreme_share": (sum(h in (0, cycle) for h in chosen) / len(chosen)) if chosen else None,
                "split_change_rate": changes / (len(chosen) - 1) if len(chosen) > 1 else None,
            }
        h = sum(v["H_green_s"] for v in per_tls.values())
        v = sum(v["V_green_s"] for v in per_tls.values())
        shares = [p["H_share"] for p in per_tls.values() if p["H_share"] is not None]
        cycle = self.decisions[0][2] if self.decisions else 10
        hist = {}
        for _, row, _ in self.decisions:
            for value in row:
                hist[value] = hist.get(value, 0) + 1
        n = sum(hist.values())
        return {
            "green_cycle_s": cycle,
            "demand_H_share": self.demand_h_share,
            "network_H_green_share": h / (h + v) if h + v else None,
            "H_green_share_minus_demand_share": (h / (h + v) - self.demand_h_share
                                                 if h + v and self.demand_h_share is not None else None),
            "tls_H_share_min": min(shares) if shares else None,
            "tls_H_share_max": max(shares) if shares else None,
            "tls_H_share_sd": st.pstdev(shares) if len(shares) > 1 else None,
            "mean_H_green_s_per_cycle": (sum(k * c for k, c in hist.items()) / n) if n else None,
            "H_green_s_distribution": {str(k): hist[k] / n for k in sorted(hist)} if n else {},
            "extreme_share": st.mean(p["extreme_share"] for p in per_tls.values()
                                     if p["extreme_share"] is not None) if self.decisions else None,
            "split_change_rate": st.mean(p["split_change_rate"] for p in per_tls.values()
                                         if p["split_change_rate"] is not None) if len(self.decisions) > 1 else None,
            "decisions_per_tls": len(self.decisions),
            "per_tls": per_tls,
        }

    def write(self, output_dir):
        path = Path(output_dir) / "green_time" / f"{self.policy}_seed_{self.seed}.csv"
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.writer(handle)
            writer.writerow(["time_s", "green_cycle_s"] + [f"H_green_s_{tid}" for tid in self.ids])
            for second, row, cycle in self.decisions:
                writer.writerow([second, cycle] + row)
        return path
