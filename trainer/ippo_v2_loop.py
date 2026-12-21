"""IPPO schedule v2: validation-driven training cycle migrated from MacLight-benchmark.

Ported from MacLight-benchmark ``run_IPPO_green_split_diagnostic.py`` /
``train/ippo_training_control.py`` onto the LibSignal ``TSCTrainer``. Only the
training *cycle* is new; observation, reward, network and PPO loss of
``IPPO_pfrl`` and the 12 s green-split executor are unchanged.

Per model seed:
* episode e (1-based) uses a freshly generated T1_M_B_Static route
  (4000 veh, H/V 2000) with route seed ``100000 + seed*5000 + (e-1)`` and SUMO
  runtime seed ``seed*100000 + e``;
* one PPO update per complete episode; the time-limit end is a truncation;
* every 25 episodes: deterministic validation on route seeds 100-104,
  ``ValidationControl`` decides best checkpoint / LR halving / early stop;
* ``last.pt`` (resumable bundle) every episode, ``episode_XXXX.pt`` every 25,
  ``best.pt`` on every lower valid validation TTT.

Junction collisions (mostly protected-G left/through conflicts) are recorded
in the metrics but never stop or gate training (decision 2026-12-01); formal
vehicle-service validity thresholds are not frozen, so ``best.pt`` only
certifies a complete validation.
"""

from dataclasses import replace
import hashlib
import json
import os
from pathlib import Path
import random
import time
import xml.etree.ElementTree as ET

import numpy as np
import torch

from common.registry import Registry
from scenario.demand_generator import generate_flows
from scenario.route_generator import generate_routes
from scenario.scenario_config import CONFIG
from trainer.ippo_training_control import ScheduleRules, ValidationControl

ROOT = Path(__file__).resolve().parents[1]
SCHEDULE_CONFIG = ROOT / "configs/experiments/T1_M_B_Static_IPPO_v2.json"
CHECKPOINT_FORMAT = "TSC2bin-IPPO-pfrl-schedule-v2"


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def training_route_seed(model_seed, episode):
    """seed_plan.yaml: 100000 + training_seed*5000 + episode_index (0-based)."""
    index = episode - 1
    if not 0 <= index < 4000:  # same range as benchmark_preflight.episode_route_seed
        raise ValueError("episode index outside the seed_plan range")
    return 100_000 + model_seed * 5_000 + index


def runtime_seed(model_seed, episode):
    return model_seed * 100_000 + episode


def make_route(net_file, folder, route_seed, demand):
    """Generate (or reuse and re-verify) one T1_M_B_Static route realization."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    route = folder / f"seed_{route_seed}.rou.xml"
    meta_path = folder / f"seed_{route_seed}.json"
    if route.exists() and meta_path.exists():
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        if meta["route_sha256"] != sha256(route):
            raise ValueError(f"Route file changed on disk: {route}")
    else:
        config = replace(CONFIG, seed=route_seed, demand_vph=demand["total_vph"],
                         duration_s=demand["duration_s"])
        flows, manifest = generate_flows(net_file, folder / f"seed_{route_seed}.flows.xml", config,
                                         axis_demand_vph={"H": demand["H_vph"], "V": demand["V_vph"]})
        generate_routes(net_file, flows, route, config)
        meta = {"route_seed": route_seed, "route_sha256": sha256(route),
                "network_sha256": sha256(net_file),
                "H_scheduled": manifest["H_scheduled"], "V_scheduled": manifest["V_scheduled"],
                "total_scheduled": manifest["total_scheduled"]}
        meta_path.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    departures = sorted(float(v.get("depart")) for v in ET.parse(route).getroot().iter("vehicle"))
    expected = demand_total(demand)
    if len(departures) != expected or meta["total_scheduled"] != expected:
        raise ValueError(f"{route} has {len(departures)} vehicles, expected {expected}")
    if not all(0 <= d < demand["duration_s"] for d in departures):
        raise ValueError(f"{route} has departures outside [0, {demand['duration_s']})")
    return route, departures, meta


class EpisodeMetrics:
    """Per-second network metrics (TTT in veh*h). Speed/delay only when detailed."""

    def __init__(self, departures, detailed):
        self.departures = departures
        self.detailed = detailed
        self.next_departure = 0
        self.vehicle_seconds = 0
        self.speed_sum_mps = 0.0
        self.delay_seconds = 0.0
        self.latent_vehicle_seconds = 0
        self.inserted = self.completed = 0
        self.collisions = self.teleports = 0
        self.seconds = 0

    def observe(self, eng):
        self.seconds += 1
        now = eng.simulation.getTime()
        while self.next_departure < len(self.departures) and self.departures[self.next_departure] < now:
            self.next_departure += 1
        self.inserted += eng.simulation.getDepartedNumber()
        self.completed += eng.simulation.getArrivedNumber()
        self.teleports += eng.simulation.getStartingTeleportNumber()
        self.collisions += eng.simulation.getCollidingVehiclesNumber()
        self.latent_vehicle_seconds += max(0, self.next_departure - self.inserted)
        self.vehicle_seconds += eng.vehicle.getIDCount()
        if self.detailed:
            for vehicle in eng.vehicle.getIDList():
                speed = eng.vehicle.getSpeed(vehicle)
                allowed = eng.vehicle.getAllowedSpeed(vehicle)
                self.speed_sum_mps += speed
                if allowed > 0:
                    self.delay_seconds += max(0.0, 1.0 - speed / allowed)

    def summary(self, horizon_s):
        out = {
            "simulation_duration_seconds": self.seconds,
            "complete_horizon": self.seconds == horizon_s,
            "TTT_veh_h": self.vehicle_seconds / 3600.0,
            "scheduled": len(self.departures), "due_by_end": self.next_departure,
            "inserted": self.inserted, "completed": self.completed,
            "pending": max(0, self.next_departure - self.inserted),
            "average_latent_demand_veh": self.latent_vehicle_seconds / max(1, self.seconds),
            "throughput_veh_h": self.completed / max(1, self.seconds) * 3600.0,
            "collision_vehicles": self.collisions, "teleports_started": self.teleports,
            "teleport_subtype": "unavailable (collision vs jam not separated)",
        }
        if self.detailed:
            out["average_speed_kmh"] = (3.6 * self.speed_sum_mps / self.vehicle_seconds
                                        if self.vehicle_seconds else None)
            out["delay_s_per_inserted"] = (self.delay_seconds / self.inserted
                                           if self.inserted else None)
        return out


def run_episode(trainer, departures, learn):
    """One 3600 s episode with the legacy LibSignal step order; returns metrics."""
    env, agents, steps, interval = trainer.env, trainer.agents, trainer.steps, trainer.action_interval
    trainer.metric.clear()
    last_obs = env.reset()
    for agent in agents:
        agent.reset()
    metrics = EpisodeMetrics(departures, detailed=not learn)
    rounds = 0
    action_counts = np.zeros(11, dtype=np.int64)
    i = 0
    while i < steps:
        last_phase = np.stack([ag.get_phase() for ag in agents])
        actions = np.stack([ag.get_action(last_obs[idx], last_phase[idx], test=not learn)
                            for idx, ag in enumerate(agents)])
        np.add.at(action_counts, actions.flatten().astype(int), 1)
        rewards_list = []
        for _ in range(interval):
            obs, rewards, _dones, _ = env.step(actions.flatten())
            i += 1
            rewards_list.append(np.stack(rewards))
            metrics.observe(trainer.world.eng)
        rewards = np.mean(rewards_list, axis=0)
        trainer.metric.update(rewards)
        rounds += 1
        if learn:
            truncated = i >= steps
            cur_phase = np.stack([ag.get_phase() for ag in agents])
            for idx, ag in enumerate(agents):
                ag.observe_transition(obs[idx], cur_phase[idx], rewards[idx],
                                      terminal=False, truncated=truncated)
        last_obs = obs
    if learn and not all(ag.rollout_is_empty() for ag in agents):
        raise RuntimeError("PPO rollout is not aligned with the episode; an update was skipped")
    summary = metrics.summary(steps)
    summary.update(rounds=rounds, local_transitions=rounds * len(agents),
                   action_counts=action_counts.tolist(),
                   mean_agent_reward=float(trainer.metric.rewards()))
    return summary


def _rng_state():
    return {"python": random.getstate(), "numpy": np.random.get_state(),
            "torch": torch.get_rng_state()}


def _set_rng_state(state):
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch"])


def _jsonl(path, record):
    with Path(path).open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(record, ensure_ascii=False) + "\n")


def _save(path, trainer, episode, controller, context):
    state = {"format": CHECKPOINT_FORMAT, "episode": episode, **context,
             "agents": [ag.checkpoint_state() for ag in trainer.agents],
             "validation_control": controller.state_dict(), "rng": _rng_state()}
    tmp = Path(str(path) + ".tmp")
    torch.save(state, tmp)
    _replace_with_retry(tmp, path)


def _replace_with_retry(source, target, attempts=12, first_wait_s=0.25):
    """os.replace that tolerates transient Windows locks (Defender, indexer, IDE).

    ~30 s of total back-off; a persistent lock is still raised.
    """
    for attempt in range(attempts):
        try:
            os.replace(source, target)
            return
        except PermissionError:
            if attempt == attempts - 1:
                raise
            time.sleep(min(first_wait_s * 2 ** attempt, 8.0))


def _trim_logs_to_checkpoint(run_dir, episode):
    """On resume, move JSONL rows written after the checkpoint into *.orphaned.jsonl.

    A crash between logging an episode and saving last.pt leaves rows that the
    resumed run will write again; they are kept for inspection, not deleted.
    """
    for name in ("training.jsonl", "validation.jsonl"):
        path = Path(run_dir) / name
        if not path.exists():
            continue
        lines = path.read_text(encoding="utf-8").splitlines(keepends=True)
        keep = [line for line in lines if json.loads(line)["episode"] <= episode]
        extra = [line for line in lines if json.loads(line)["episode"] > episode]
        if extra:
            with path.with_suffix(".orphaned.jsonl").open("a", encoding="utf-8") as stream:
                stream.writelines(extra)
            tmp = path.with_suffix(".jsonl.tmp")
            tmp.write_text("".join(keep), encoding="utf-8")
            _replace_with_retry(tmp, path)


def train_schedule_v2(trainer):
    options = Registry.mapping['trainer_mapping']['setting'].param['ippo_schedule']
    config = json.loads(SCHEDULE_CONFIG.read_text(encoding="utf-8"))
    world, logger = trainer.world, trainer.logger
    model_seed = trainer.seed
    if model_seed is None:
        raise ValueError("IPPO schedule v2 requires --seed (one model seed per run)")
    if any(not hasattr(ag, "observe_transition") for ag in trainer.agents):
        raise ValueError("IPPO schedule v2 requires the ppo_pfrl agent")
    smoke = trainer.steps != config["episode_seconds"] or options["validation_interval"] is not None
    if trainer.steps // trainer.action_interval * trainer.action_interval != trainer.steps:
        raise ValueError("Episode horizon must be a whole number of physical cycles")
    rules = ScheduleRules.from_config(config, max_episodes=options["max_episodes"],
                                      validation_interval=options["validation_interval"])
    if rules.max_episodes > config["max_episodes"]:
        raise ValueError(f"max episodes is capped at {config['max_episodes']}")
    demand = dict(config["demand"], duration_s=trainer.steps)
    if options.get("train_demand_vph"):
        h, v = options["train_demand_vph"]
        if min(h, v) <= 0:
            raise ValueError("--train-demand-vph values must be positive")
        demand.update(H_vph=h, V_vph=v, total_vph=h + v)
    train_demand = {"H": demand["H_vph"], "V": demand["V_vph"]}
    net_file = Path(world.net)
    run_dir = Path(Registry.mapping['logger_mapping']['path'].path) / "ippo_v2" / f"model_seed_{model_seed}"
    last = run_dir / "last.pt"
    context = {"model_seed": model_seed, "schedule_id": config["schedule_id"],
               "network_sha256": sha256(net_file), "episode_seconds": trainer.steps,
               "status": ("smoke_" if smoke else "") + "collisions_recorded_nonblocking_validity_thresholds_pending",
               "signal_contract": {"left_turn_signal": world.left_turn_signal,
                                   "green_cycle_s": world.signal_green_cycle_s,
                                   "clearance_s": world.signal_clearance_s},
               "ppo_settings": trainer.agents[0].ppo_settings,
               "train_demand_vph": train_demand}
    if options["resume"]:
        if not last.exists():
            raise FileNotFoundError(
                f"--resume found no checkpoint at {last}. Start this model seed first without "
                f"--resume (e.g. the 200-episode pilot: --episodes 200), then resume it.")
        state = torch.load(last, map_location="cpu", weights_only=False)
        if state["format"] != CHECKPOINT_FORMAT:
            raise ValueError("Incompatible checkpoint format")
        # Checkpoints written before --train-demand-vph existed were all trained at 2000/2000.
        state.setdefault("train_demand_vph", {"H": 2000, "V": 2000})
        for key in ("model_seed", "schedule_id", "network_sha256", "episode_seconds", "signal_contract",
                    "train_demand_vph"):
            if state[key] != context[key]:
                raise ValueError(f"Resume {key} mismatch: {state[key]} != {context[key]}")
        for ag, saved in zip(trainer.agents, state["agents"]):
            ag.load_checkpoint_state(saved)
        controller = ValidationControl.from_state_dict(state["validation_control"], rules)
        _set_rng_state(state["rng"])
        _trim_logs_to_checkpoint(run_dir, state["episode"])
        start = state["episode"] + 1
        if controller.should_skip_resume(state["episode"]):
            logger.info(f"model_seed={model_seed} already stopped at episode {state['episode']}")
            return
    else:
        if run_dir.exists() and any(run_dir.iterdir()):
            raise FileExistsError(f"Refusing to overwrite {run_dir}; use --resume or a new --prefix")
        run_dir.mkdir(parents=True, exist_ok=True)
        controller, start = ValidationControl(rules=rules), 1
        (run_dir / "schedule_config.json").write_text(
            json.dumps({**config, "demand": {k: v for k, v in demand.items() if k != "duration_s"},
                        "demand_override": bool(options.get("train_demand_vph")),
                        "resolved_rules": controller.state_dict()["rules"],
                        "smoke": smoke, "episode_seconds": trainer.steps}, indent=2) + "\n",
            encoding="utf-8")
    validation_routes = [make_route(net_file, run_dir / "routes" / "validation", seed, demand)
                         for seed in config["validation_route_seeds"]]
    optimizers = [ag.optimizer for ag in trainer.agents]
    totals_path = run_dir / "computation.json"
    totals = (json.loads(totals_path.read_text(encoding="utf-8")) if options["resume"] and totals_path.exists()
              else {"training_wall_s": 0.0, "validation_wall_s": 0.0, "network_rounds": 0,
                    "local_transitions": 0, "ppo_updates_per_agent": 0, "episodes": 0,
                    "validation_runs": 0, "training_gflops": None,
                    "gflops_status": "not profiled"})

    for episode in range(start, rules.max_episodes + 1):
        started = time.perf_counter()
        route_seed = training_route_seed(model_seed, episode)
        route, departures, meta = make_route(net_file, run_dir / "routes" / "training", route_seed, demand)
        world.set_episode_inputs(route_file=route, runtime_seed=runtime_seed(model_seed, episode),
                                 scheduled_demand=meta["total_scheduled"])
        summary = run_episode(trainer, departures, learn=True)
        lrs = sorted({float(g["lr"]) for opt in optimizers for g in opt.param_groups})
        stats = [ag.get_training_stats() for ag in trainer.agents]
        wall = time.perf_counter() - started
        record = {"episode": episode, "model_seed": model_seed, "route_seed": route_seed,
                  "route_sha256": meta["route_sha256"],
                  "sumo_runtime_seed": runtime_seed(model_seed, episode),
                  "learning_rates": lrs, "metrics": summary,
                  "ppo": {key: float(np.nanmean([s[key] for s in stats]))
                          for key in ("average_policy_loss", "average_value_loss",
                                      "average_entropy", "average_approx_kl", "n_updates")
                          if all(key in s for s in stats)},
                  "wall_clock_s": wall}
        _jsonl(run_dir / "training.jsonl", record)
        totals.update(training_wall_s=totals["training_wall_s"] + wall,
                      network_rounds=totals["network_rounds"] + summary["rounds"],
                      local_transitions=totals["local_transitions"] + summary["local_transitions"],
                      ppo_updates_per_agent=int(stats[0]["n_updates"]), episodes=episode)
        logger.info(f"[ippo_v2] seed={model_seed} episode={episode}/{rules.max_episodes} "
                    f"TTT={summary['TTT_veh_h']:.3f} veh-h reward={summary['mean_agent_reward']:.4f} "
                    f"completed={summary['completed']} wall={wall:.1f}s")

        decision = None
        if episode % rules.validation_interval == 0:
            v_started = time.perf_counter()
            rng = _rng_state()
            results = []
            for v_route, v_departures, v_meta in validation_routes:
                world.set_episode_inputs(route_file=v_route, runtime_seed=config["validation_sumo_runtime_seed"],
                                         scheduled_demand=v_meta["total_scheduled"])
                results.append({"route_seed": v_meta["route_seed"],
                                "route_sha256": v_meta["route_sha256"],
                                "metrics": run_episode(trainer, v_departures, learn=False)})
            _set_rng_state(rng)
            # Completeness only; formal vehicle-service / safety thresholds are decision_required.
            complete = all(r["metrics"]["complete_horizon"] and
                           r["metrics"]["scheduled"] == demand_total(demand) for r in results)
            mean_ttt = float(np.mean([r["metrics"]["TTT_veh_h"] for r in results]))
            decision = controller.observe(episode, mean_ttt, complete, optimizers)
            v_wall = time.perf_counter() - v_started
            totals.update(validation_wall_s=totals["validation_wall_s"] + v_wall,
                          validation_runs=totals["validation_runs"] + len(results))
            _jsonl(run_dir / "validation.jsonl", {
                "episode": episode, "model_seed": model_seed, "mean_TTT_veh_h": mean_ttt,
                "complete": complete, "formal_validity": None, "route_results": results,
                "decision": decision, "controller": controller.state_dict(),
                "learning_rates_after": sorted({float(g["lr"]) for opt in optimizers for g in opt.param_groups}),
                "wall_clock_s": v_wall})
            logger.info(f"[ippo_v2] validation episode={episode} mean_TTT={mean_ttt:.3f} "
                        f"complete={complete} decision={decision}")
            if decision["save_best"]:
                _save(run_dir / "best.pt", trainer, episode, controller, context)
            _save(run_dir / f"episode_{episode:04d}.pt", trainer, episode, controller, context)
        _save(last, trainer, episode, controller, context)
        totals_tmp = totals_path.with_suffix(".json.tmp")
        totals_tmp.write_text(json.dumps(totals, indent=2) + "\n", encoding="utf-8")
        _replace_with_retry(totals_tmp, totals_path)
        if decision and decision["stop"]:
            logger.info(f"[ippo_v2] stop at episode {episode}: {decision['reason']}")
            break


def demand_total(demand):
    """Scheduled vehicles, rounded per axis exactly as scenario.demand_generator does."""
    return sum(round(demand[f"{axis}_vph"] * demand["duration_s"] / 3600) for axis in ("H", "V"))
