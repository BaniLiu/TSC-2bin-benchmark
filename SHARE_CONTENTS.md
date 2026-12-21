# TSC-2bin-benchmark — shared copy (2026-12-21)

Cleaned copy of `C:\Code\TSC-2bin-benchmark`. Code, configs, docs, unit tests, the frozen
2bin policy, the two formal PPO checkpoints and the formal evaluation results are kept.
Smoke tests, probes, diagnostics, superseded runs, intermediate checkpoints, environment-repair
notes and the unused LibSignal datasets (`data/raw_data`) are not included.

## Common protocol
SUMO 1.26 (libsumo), IDM, protected G (no all-red), T1 4x4 network (`data/tsc2bin/canonical_netgen_4x4`),
7200 s horizon with 900 s warm-up (statistics over 900–7200 s), evaluation seeds 1000–1009.
Green cycle 10 s unless the directory starts with `c60_` (60 s). Action a in 0..10 = H share in tenths.

## Models
- `2bin_policy.pt` — frozen 2bin DQN (trained in the abstract two-bin model, CycTm = 10).
- `data/output_data/.../ippo_v2/.../best.pt` — PPO-4000 (IPPO, trained at 2000+2000 veh/h, 10 s cycle).
- `data/output_data/.../ippo_v2_d8000/.../best.pt` — PPO-8000 (trained at 4000+4000 veh/h, 10 s cycle).
- Proportional, Back-Pressure (scheme A), Fixed-Time 5/5 — rule-based, in `tools/evaluate_run1.py`.

## Scenarios
| Run | Network | Demand (veh/h) |
|---|---|---|
| Run0 | T1 | H 2500 constant; V 2500 → 10000 (1800–3600 s) → 2500 |
| Run1 | T1 | Low, balanced 1000:1000 |
| Run2 | T1 | Peak, H:V = 2500:7500 |
| Run3 | T2 (T1 + 200 m centre block) | Low, H:V = 500:1500 |
| Run4 | T2 | Peak, balanced 5000:5000 |

## Results (`artifacts/`)
| Directory | Cycle | Content |
|---|---|---|
| `L6_run1` … `L6_run4` | 10 s | 2bin, PPO-4000, Fixed-Time |
| `L6_run1_ppo8000` … `L6_run4_ppo8000` | 10 s | PPO-8000 |
| `L6_run1_rules` … `L6_run4_rules` | 10 s | Proportional, Back-Pressure |
| `c10_run0_h2500_v10000`, `c10_run0_h2500_v10000_rules` | 10 s | Run0: 2bin, PPO-4000, Fixed-Time / Proportional, Back-Pressure |
| `c10_run2_mirror_H7500_V2500_a/_b/_compare` | 10 s | Run2 with H and V swapped (2bin, Fixed-Time) |
| `c60_run1` … `c60_run4` | 60 s | 2bin, Fixed-Time (cycle sensitivity) |
| `c60_run0_h2500_v10000_rules`, `c60_run1_rules` … `c60_run4_rules` | 60 s | Proportional, Back-Pressure, Fixed-Time |
| `L6_compare_run1_4_ppo4000_8000`, `compare_run0_4_five_models`, `compare_c60_run0_4_rules` | — | Paired summaries (`summary.csv/.md`, green-time summaries, figures) |
| `L6_run1_4_results.xlsx`, `Run0_4_five_models_results.xlsx`, `C60_Run0_4_rules_results.xlsx` | — | Summary tables (mean / SD / green time) |

Each result directory holds `results.json`, `metadata.json`, per-second `time_series/`,
per-decision `green_time/`, the generated `routes/` and SUMO logs. Absolute paths inside the
JSON files still point to the original `C:\Code\TSC-2bin-benchmark` location.

## Reproduce
See `README.md`, `docs/SIGNAL_CONTROL_CONTRACT.md` and `docs/benchmark/`. Example:
`python tools/evaluate_run1.py --run Run2 --policies 2bin Fixed-Time Proportional Back-Pressure --output artifacts/my_run2`
(add `--t2-center-block-m 200` for Run3/Run4, `--green-cycle-s 60` for the 60 s cycle;
Run0: `--run0-h-vph 2500 --run0-v-base-vph 2500 --surge-vph 10000`).
