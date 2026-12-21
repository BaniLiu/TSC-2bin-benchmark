# Canonical T1 signal-control contract

## 2026-12-14 (later the same day): back to the 10 s cycle

- Default cycle for every controller is again **10 s** (H = a s, V = 10 − a s; Fixed-Time 5/5 s; 360 decisions per 3600 s episode). Reason: the 2bin DQN was trained with `CycTm = 10` (one abstract-model step = one 10 s cycle), so 10 s is the training-consistent deployment.
- The 60 s results (`artifacts/c60_run0` … `c60_run4`) are kept as a cycle-length sensitivity analysis, not as the formal setting.
- The 10 s PPO checkpoints (PPO-4000, PPO-8000) are in contract again. The 60 s section below is historical.


## 2026-12-14: 60 s cycle for every controller

- All controllers (2bin, RL, Fixed-Time) now use a **60 s** green cycle without all-red; protected G is unchanged.
- The RL/2bin action space is unchanged (`Discrete(11)`). Action `a` is the H share in tenths of the cycle: H = 6a s and V = 60 − 6a s; for 2bin, raw action `r` (V tenths) gives H = 6(10 − r) s. Fixed-Time 5/5 gives H 30 s and V 30 s. One decision is made per 60 s, i.e. 60 decisions per 3600 s episode and 105 per post-warm-up test window.
- Set via `configs/sim/sumo_netgen_t1.cfg` (`effective_green_cycle_s`, `physical_cycle_s`, `fixed_time_green_cycle_s`). `run.py` now only checks that these values are self-consistent, and `GreenSplitExecutor` takes its cycle from the cfg.
- PPO checkpoints trained on the 10 s cycle are rejected by `evaluate_run1.py` unless `--allow-ppo-contract-mismatch` is passed, in which case they are recorded as out-of-contract frozen policies. They also cannot be resumed for training. A benchmark-grade PPO needs retraining under the 60 s contract.
- The 2bin DQN was pre-trained on its abstract two-bin model and is deployed unchanged; each of its 11 actions now spans 6 s of green instead of 1 s.

## Contract of 2026-11-25 (MacLight-style), 10 s cycle until 2026-12-14

- **Protected G:** at runtime both green states are rebuilt as in MacLight `build_two_phase_states`. Every movement of the served axis, left turns included, becomes `G`, and every other movement `r` (`GGGgrrrrGGGgrrrr` → `GGGGrrrrGGGGrrrr`). This is done by `world.green_split.protect_green_states`, which checks that no link is green in both phases. The source net file is not modified.
- **No all-red:** `clearance_per_transition_s = 0`. The runtime program has only the two green phases, and the executor switches directly from H green to V green.
- **RL / 2bin:** 10 s cycle, action `a`: H = `a` s, V = `10−a` s; the decision interval is 10 s, i.e. 360 decisions per 3600 s episode.
- **Fixed-Time:** action 5 on the same **10 s** cycle as RL/2bin (H 5 s, V 5 s), restored on 2026-12-03. From 2026-11-25 to 2026-12-03 it ran on an 80 s cycle (40/40). Other cycles: `evaluate_run1.py --fixed-time-cycle-s`.
- **Collisions recorded, not gating (2026-12-01):** `--collision.check-junctions true`, `--collision.action teleport`. A detected collision teleports the vehicle onward and is counted (`junction_collisions` in evaluations, `collision_vehicles` in IPPO metrics). It never stops a run, gates training or selects checkpoints. Safety is not a research focus here. Checks on 2026-11-27 showed that the collisions are mostly protected-G conflicts between left turns and opposing through traffic within a phase, i.e. a property of the signal plan rather than of a controller. With collision checking on or off, TTT differs by less than 0.2 %.
- The old checkpoint `T1_M_B_Static_IPPO` (12 s, permissive `g`, all-red) was trained under a different contract. It is evaluated here as a frozen out-of-contract policy and needs retraining before it can serve as a formal benchmark.

## Historical contract (until 2026-11-25)

The scenario has 16 independently controlled intersections. The generated Net_Gen network contains two green states: physical phase 0 serves V and physical phase 1 serves H. When LibSignal takes control, it appends physical phase 2, whose **every controlled signal link is `r`**. The two green states retain protected `G` through/right and permissive `g` left turns. The all-red phase is never an RL action.

The RL action remains an integer `a ∈ {0,…,10}` and the IPPO categorical head remains 11-wide. The current requested action table is `H_green=a`, `V_green=10−a`: `a=0` means H=0/V=10, `a=5` means H=5/V=5, and `a=10` means H=10/V=0. This updates the earlier V-first naming to the user's explicit H-first contract; old checkpoint action labels therefore do not have the same traffic meaning, though their tensor shape is unchanged.

For 2bin benchmark tests, load the project-root `2bin_policy.pt` (SHA-256 `8d7226eaa21263a1a2c362b12ca13a9b5b572a7ce1ce85d723bd35e73762c97d`). Compute each incoming link density as `edge vehicle count / Net_Gen graph link length in km`. The state is fixed to the mean of incoming link densities by direction, ordered `[V,H]`; the evaluator only accepts `--twobin-state-agg mean`. The T1 graph link length is 400 m; T2 uses 200 m for the central blocks and 400 m elsewhere. Do not use lane jam-capacity-normalized counts. The raw 2bin action indexes V green seconds; convert to executor action `H=10−raw_action`. Earlier Run1–Run3 outputs using the sum aggregation and Wiedemann vehicles, and the exploratory Run1 max-aggregation output, remain historical.

Newly generated route files define `<vType id="car" carFollowModel="IDM" accel="2.6" decel="4.5" sigma="0.5" length="5.0" minGap="2.5" maxSpeed="8.33333333" vClass="passenger"/>`. The existing PPO checkpoint still receives its original eight LibSignal lane-count features; no PPO network or training state is changed by the 2bin mean state.

`effective_green_cycle = 10 s`, `clearance_per_transition = 1 s`, and `physical_cycle = 12 s`. Each action executes H green for `a` seconds, one full all-red second, V green for `10−a` seconds, then one full all-red second. Both all-red slots occur even when the adjacent green duration is zero. The action is latched at the beginning of each 12-second physical cycle, and intermediate environment steps cannot change that cycle's split. The T1-specific simulator configuration supplies these three values; `build_config` sets the trainer's action interval to 12 only for `green_split_2phase`, leaving other LibSignal scenarios at their original interval. The LibSignal training episode remains 3600 wall-clock seconds, or 300 decisions per intersection. Static-demand tests use a separate 7200 s horizon with 900 s warm-up excluded from analysis.

LibSignal's logical phase observation remains H or V and has two entries if enabled. During each all-red slot it retains the preceding logical H/V label; the true physical phase is separately recorded as phase 2. The active IPPO observation remains incoming-lane vehicle count. Observation shape, reward, actor/critic network, PPO implementation, and 11-action head are unchanged. The original `phase_select` world mode remains the default for other LibSignal scenarios.

The generated network file itself retains its two original green states for compatibility with source geometry and phase auditing. The physical all-red state is appended when the T1 LibSignal world creates its runtime signal program. Direct SUMO use of the network file without the T1 executor therefore does not implement the 12-second contract.

Other LibSignal algorithms retain their original phase-selection behavior in `phase_select` mode. The T1 trainer rejects them in `green_split_2phase` until each receives an explicit 11-action adapter. Pressure-based policies can read both `G` and `g` movement availability with separate protected/permissive labels; an appropriate pressure weight for permissive `g` remains undecided and is not inferred here.

`scheduled demand` is the 4000 vehicles written to the one-hour route plan. `inserted vehicles` are departures actually admitted by SUMO; `completed trips` are arrivals; `pending vehicles` are scheduled vehicles still waiting to depart. Runtime logs keep these quantities separate.
