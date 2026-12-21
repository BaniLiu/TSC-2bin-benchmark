# Benchmark implementation audit — 2026-10-22

This audit distinguishes code present in the checkout from a benchmark algorithm ready to train under the common 11-action/12-second contract. No baseline other than IPPO currently has that adapter. The project root has no usable `.git` metadata, so a source commit cannot be recorded here. The external `2bin_DRL_TSC-test` is reference material only.

## Common runtime

`world/world_sumo.py` constructs 16 `Intersection` objects on the canonical net. In `green_split_2phase`, it exposes two logical green phases, appends an all-`r` physical phase, and sends actions to `GreenSplitExecutor`. `environment.py` builds `MultiDiscrete([agent.action_space.n] × sub_agents)` and delegates observation/reward to each agent. `trainer/tsc_trainer.py:create_agents` explicitly rejects any `green_split_2phase` agent other than `ppo_pfrl`. This is the hard adapter boundary; a 2-phase action index is **not** an 11-bin green duration.

The original Net_Gen action indexed V first; the current benchmark contract follows the later explicit user requirement `a=H seconds, V=10−a`. Do not load or interpret an old policy without an action-label migration audit.

## Algorithm inventory

| Planned algorithm | Actual class / entry | State and reward in this checkout | Model and action interface | Readiness |
|---|---|---|---|---|
| IPPO | `agent/ppo_pfrl.py:IPPO_pfrl`, `ppo_pfrl` | Incoming `lane_count` (8 values/TLS); after `reset`, reward is negative mean incoming `lane_waiting_time_count`, divided by 224 and clipped to [-4,4]. Constructor initially uses `lane_waiting_count`, then `reset` replaces it. | Sixteen separate 2×64 MLP actor/value pairs; local value head, no joint critic or parameter sharing. PFRL PPO; Discrete(11) only in green-split mode. | `config_ready`; training blockers remain. |
| IDQN | `agent/dqn.py:DQNAgent`, `dqn` | Incoming `lane_count`; negative mean `lane_waiting_count`. | Independent DQN, RMSprop, replay and target network; currently `Discrete(len(phases))` phase select. | `adapter_required`. |
| MPLight | `agent/mplight.py:MPLightAgent`, `mplight` | Actual generators read incoming `lane_count` and negative mean `lane_waiting_count`; do not describe this checkout as already using a verified pressure reward. | Shared FRAP-like phase-pair model, PFRL DQN/replay, signal-configuration-specific phase pairs. Not an 11-split controller. | `adapter_required`; canonical T1 signal mapping missing. |
| CoLight | `agent/colight.py:CoLightAgent`, `colight` | Graph node incoming `lane_count`; negative mean `lane_waiting_count`. | Shared graph-attention Q network, graph adjacency, replay/target; output is masked phase select. | `adapter_required`; graph and split mapping require verification. |
| MacLight | No class/entry in main project's `agent/` | Original external autoencoder/global representation must be audited separately. | No compatible implementation here. | `not_ready`. |
| MAPG | No MAPG class/entry. `maddpg` exists but is a distinct actor–critic algorithm. | Cannot infer a MAPG state or reward from MADDPG. | Original MAPG policy-gradient architecture absent. | `not_ready`. |
| MAPPO | No MAPPO class/entry. `ppo` and `ppo_pfrl` are not MAPPO. | Unknown until implementation chosen. | Joint/centralized critic information scope unresolved. | `not_ready`. |
| Fixed-Time | `agent/fixedtime.py:FixedTimeAgent`, `fixedtime` | Lane count/reward generators exist but fixed policy does not optimize reward. | Phase-select schedule; 5/5 executor variant and validation-calibrated split are not yet wired. | `adapter_required`; no RL budget. |
| Back-Pressure | No verified equivalent. Related code: `agent/maxpressure.py:MaxPressureAgent`, `maxpressure` | The related agent reads lane counts and calculates a pressure-like score. | No optimizer; native phase-select. Equivalence to the planned Back-Pressure baseline, the 11-split mapping and permissive `g` weighting are unresolved. | `not_ready`; no RL budget. |

## Effective hyperparameters versus declarations

`IPPO_pfrl._build_model` constructs `torch.optim.Adam(..., lr=2.5e-4, eps=1e-5)` and PFRL `PPO(..., clip_eps=0.1, clip_eps_vf=0.2, update_interval=360, minibatch_size=360, epochs=4, entropy_coef=0.001, max_grad_norm=0.5)`. PFRL's installed constructor supplies omitted defaults `gamma=0.99`, `lambd=0.95`, `value_func_coef=1.0`, and `act_deterministically=False`. The latter means `test=True` plus `eval_mode()` alone does **not** establish deterministic frozen evaluation. The config YAML still declares `learning_rate=1e-4`, `gamma=0.95`, `batch_size=64`, and `grad_clip=5.0`, but those four model keys are not consumed by this `_build_model`; the preflight extracts the actual call and asserts the effective values. We deliberately did not edit the PPO architecture or silently substitute the proposed clip 0.2.

The trainer's 3600 wall-clock steps and 12-step action interval produce 300 local policy decisions per episode. PFRL `update_interval=360` counts transitions per **independent agent**; it is not the 300 network-wide decision count. The wrapper's deque capacity 5000 does not set PFRL's on-policy update interval. No target network is used for IPPO. `configs/tsc/ppo_pfrl.yml` now disables automatic per-episode test runs and requests checkpoint every 100 episodes; saved files are currently model state dictionaries only, without config/seed/SUMO/route metadata.

For IDQN, the constructor reads LR/gamma/batch/epsilon from `Registry` and uses RMSprop, a deque replay buffer and a target Q network; the current T1-unspecialized defaults are LR 0.001, gamma 0.95, batch 64, replay capacity 5000. `trainer.update_target_rate=10` is tested against network decision count, not optimizer-step count. MPLight reads its own YAML `learning_rate=0.001`, `gamma=0.99`, `batch_size=32`, `target_update=500`, `buffer_size=10000`, and constructs Adam/PFRL DQN; its signal-config phase-pair dependency is unresolved for T1. CoLight uses RMSprop and registry values, with T1-unspecialized defaults LR 0.001, gamma 0.95, batch 64, replay capacity 5000. Candidate LR values in `configs/benchmark/agents/` are search **proposals**, not effective values or selected settings. None of these three has a resolved 11-action constructor under the T1 contract.

The research PDF fixes one uniform T1 Medium/Balanced/Static RL training distribution and frozen generalization tests. The episode budget, seed lists, search cap and checkpoint cadence in `protocol_v1.yaml` are this preparation's proposals, not values claimed from the PDF.
