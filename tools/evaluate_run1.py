"""Frozen PPO, 2bin, and fixed-time evaluation for L6 Runs 1-4 (T1 and T2 topologies)."""

from pathlib import Path
import sys

# SUMO's native libraries must load before Torch on this Windows environment.
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import world
import libsumo

import argparse
from collections import deque
import csv
from dataclasses import replace
import hashlib
import json
import re
from types import SimpleNamespace
import xml.etree.ElementTree as ET

import torch
from torch import nn
from pfrl.nn import Branched
from pfrl.policies import SoftmaxCategoricalHead

from common import twobin_adapter
from common.time_series import TimeSeriesRecorder, aggregate, check_against_summary
from common.green_time import GreenTimeRecorder
from common.registry import Registry
from scenario.demand_generator import generate_flows
from scenario.network_generator import find_sumo_binary, generate_network
from scenario.route_generator import generate_routes
from scenario.scenario_config import CONFIG
from world.green_split import GreenSplitExecutor, protect_green_states
from world.world_sumo import World


NET = ROOT / "data/tsc2bin/canonical_netgen_4x4/canonical_netgen_4x4.net.xml"
TRAINING_NET = NET  # T1 network all RL policies were trained on; NET changes for T2 tests
SUMO_SETTINGS = json.loads((ROOT / "configs/sim/sumo_netgen_t1.cfg").read_text(encoding="utf-8"))
# Legacy LibSignal IPPO (12 s, permissive g, all-red, Wiedemann): out-of-contract, kept for regression.
PPO_DIR = ROOT / "data/output_data/tsc/sumo_ppo_pfrl/sumo_netgen_t1/T1_M_B_Static_IPPO/model"
PPO_TRAIN_LOG = ROOT / "data/output_data/tsc/sumo_ppo_pfrl/sumo_netgen_t1/T1_M_B_Static_IPPO/logger/2026_10_22-20_04_31_BRF.log"
# IPPO schedule v2 (current contract). Override with --ppo-checkpoint.
PPO_V2_DEFAULT = ROOT / "data/output_data/tsc/sumo_ppo_pfrl/sumo_netgen_t1/ippo_v2/ippo_v2/model_seed_10/best.pt"
PPO_V2_FORMAT = "TSC2bin-IPPO-pfrl-schedule-v2"
TWOBIN_MODEL = ROOT / "2bin_policy.pt"
TWOBIN_MODEL_SHA256 = "8d7226eaa21263a1a2c362b12ca13a9b5b572a7ce1ce85d723bd35e73762c97d"
TEST_HORIZON_S = 7200
FIXED_TIME_GREEN_CYCLE_S = SUMO_SETTINGS["fixed_time_green_cycle_s"]
WARMUP_S = 900
GRIDLOCK_SPEED_KMH = 1.0
GRIDLOCK_WINDOW_S = 300
RUN_SPECS = {
    # Run0 (added 2026-12-14): T1, H constant 1000 veh/h; V surge 1000 -> 8000 -> 1000 veh/h.
    # Segment times are simulation seconds (warm-up 0-900 s lies inside the first segment);
    # end=None means "until the horizon".
    "Run0": {"topology": "T1", "intensity": "Dynamic", "skew": "VSurge",
             "demand_vph": {"H": 1000, "V": 1000},
             "profile": {"H": [(0, None, 1000)],
                         "V": [(0, 1800, 1000), (1800, 3600, 8000), (3600, None, 1000)]}},
    "Run1": {"topology": "T1", "intensity": "Low", "skew": "Balanced", "demand_vph": {"H": 1000, "V": 1000}},
    # Demand levels frozen 2026-12-14 from model-independent Fixed-Time capacity
    # diagnostics: Low 2000, Peak 10000 veh/h, Asymmetric = 1:3 (V heavy).
    # Superseded plan values: Run2 1800:5400, Run4 3600:3600.
    "Run2": {"topology": "T1", "intensity": "Peak", "skew": "Asymmetric", "demand_vph": {"H": 2500, "V": 7500}},
    "Run3": {"topology": "T2", "intensity": "Low", "skew": "Asymmetric", "demand_vph": {"H": 500, "V": 1500}},
    "Run4": {"topology": "T2", "intensity": "Peak", "skew": "Balanced", "demand_vph": {"H": 5000, "V": 5000}},
}
DEMAND = 2000


class DQN(nn.Module):
    """Architecture of the locally saved two-bin model (saved as a full module)."""

    def forward(self, x):
        x = x.flatten(start_dim=1)
        return self.out(torch.relu(self.fc2(torch.relu(self.fc1(x)))))


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_ppo_v2_bundle(path, allow_contract_mismatch=False):
    """Read an IPPO schedule-v2 checkpoint and check it matches the evaluation contract."""
    bundle = torch.load(path, map_location="cpu", weights_only=False)
    if bundle.get("format") != PPO_V2_FORMAT:
        raise ValueError(f"{path} is not an IPPO schedule-v2 checkpoint")
    contract = {"left_turn_signal": SUMO_SETTINGS.get("left_turn_signal", "source_net"),
                "green_cycle_s": SUMO_SETTINGS["effective_green_cycle_s"],
                "clearance_s": SUMO_SETTINGS["clearance_per_transition_s"]}
    bundle["evaluation_signal_contract"] = contract
    bundle["out_of_contract"] = bundle["signal_contract"] != contract
    if bundle["out_of_contract"] and not allow_contract_mismatch:
        raise ValueError(f"PPO was trained under {bundle['signal_contract']}, evaluation uses {contract}. "
                         "Retrain under the current contract, or pass --allow-ppo-contract-mismatch to "
                         "evaluate it as an out-of-contract frozen policy.")
    # Frozen-policy generalisation: the policy must come from the T1 training
    # network, while the evaluation network (NET) may be a T2 variant.
    if bundle["network_sha256"] != sha256(TRAINING_NET):
        raise ValueError("PPO checkpoint was not trained on the canonical T1 network")
    if len(bundle["agents"]) != 16:
        raise ValueError("Expected 16 IPPO agents")
    return bundle


def load_policies(ppo_checkpoint=None, allow_contract_mismatch=False):
    if sha256(TWOBIN_MODEL) != TWOBIN_MODEL_SHA256:
        raise ValueError(f"Unexpected two-bin checkpoint at {TWOBIN_MODEL}")
    bundle = None if ppo_checkpoint is None else load_ppo_v2_bundle(ppo_checkpoint, allow_contract_mismatch)
    ppo = []
    for rank in range(16):
        model = nn.Sequential(
            nn.Flatten(start_dim=1, end_dim=-1), nn.Linear(8, 64), nn.ReLU(),
            nn.Linear(64, 64), nn.ReLU(),
            Branched(nn.Sequential(nn.Linear(64, 11), SoftmaxCategoricalHead()),
                     nn.Linear(64, 1)),
        )
        # Agent rank = LibSignal intersection order, identical in training and here.
        model.load_state_dict(bundle["agents"][rank]["model"] if bundle is not None else
                              torch.load(PPO_DIR / f"2000_{rank}.pt",
                                         map_location="cpu", weights_only=True))
        model.eval()
        ppo.append(model)
    # The source model was saved with torch.save(model), with DQN in __main__.
    with torch.serialization.safe_globals([DQN, nn.Linear, set]):
        twobin = torch.load(TWOBIN_MODEL, map_location="cpu", weights_only=True)
    if tuple(twobin.fc1.weight.shape)[1] != 2 or twobin.out.out_features != 11:
        raise ValueError("Two-bin checkpoint must have two state inputs and 11 actions")
    twobin.eval()
    return ppo, twobin


def lane_and_edge_layout(output):
    # Read the real LibSignal intersection/lane order once, so PPO receives the
    # same eight lane features in the same order as it did during training.
    Registry.mapping["logger_mapping"]["path"] = SimpleNamespace(path=str(output))
    source = World(str(ROOT / "configs/sim/sumo_netgen_t1.cfg"), interface="libsumo")
    ids = list(source.intersection_ids)
    lanes = []
    edges = []
    for inter in source.intersections:
        lanes.append([lane for road in inter.in_roads
                      for lane in sorted(inter.road_lane_mapping[road],
                                         key=lambda name: int(name.rsplit("_", 1)[1]))])
        edges.append(list(inter.in_roads))
    if len(ids) != 16 or any(len(row) != 8 for row in lanes):
        raise ValueError("Expected 16 intersections with 8 incoming PPO lanes each")
    junctions = {j.get("id"): (float(j.get("x")), float(j.get("y")))
                 for j in ET.parse(NET).getroot().findall("junction")}
    orientations = {}
    edge_lengths_km = {}
    for edge in ET.parse(NET).getroot().findall("edge"):
        if edge.get("id") not in {e for row in edges for e in row}:
            continue
        start, end = junctions[edge.get("from")], junctions[edge.get("to")]
        orientations[edge.get("id")] = "V" if start[0] == end[0] else "H"
        edge_lengths_km[edge.get("id")] = (((start[0] - end[0]) ** 2 +
                                             (start[1] - end[1]) ** 2) ** 0.5) / 1000
    if len(orientations) != 64:
        raise ValueError(f"Expected 64 incoming edges, found {len(orientations)}")
    for row in edges:
        axes = [orientations[edge] for edge in row]
        if axes.count("H") != 2 or axes.count("V") != 2:
            raise ValueError("Two-bin model expects two H and two V incoming edges per intersection")
    for row in lanes:
        axes = [orientations[lane.rsplit("_", 1)[0]] for lane in row]
        if axes.count("H") != 4 or axes.count("V") != 4:
            raise ValueError("Two-bin model expects four H and four V incoming lanes per intersection")
    return ids, lanes, edges, orientations, edge_lengths_km


def resolve_profile(profile, horizon_s):
    """Clip a demand profile to the horizon; end=None means 'until the horizon'."""
    if profile is None:
        return None
    resolved = {}
    for axis, segments in profile.items():
        resolved[axis] = []
        for begin, end, rate in segments:
            end = horizon_s if end is None else min(end, horizon_s)
            if begin < end:
                resolved[axis].append((begin, end, rate))
    return resolved


def scheduled_counts(demand_vph, profile):
    if profile is None:
        return {axis: round(rate * TEST_HORIZON_S / 3600) for axis, rate in demand_vph.items()}
    return {axis: sum(round(rate * (end - begin) / 3600) for begin, end, rate in segments)
            for axis, segments in profile.items()}


def generate_route(output, seed, run_id, demand_vph, profile=None):
    folder = output / "routes" / f"seed_{seed}"
    folder.mkdir(parents=True, exist_ok=True)
    config = replace(CONFIG, demand_vph=sum(demand_vph.values()),
                     duration_s=TEST_HORIZON_S, seed=seed)
    flows, manifest = generate_flows(NET, folder / "flows.rou.xml", config,
                                     axis_demand_vph=None if profile else demand_vph,
                                     axis_profile=profile)
    route, _ = generate_routes(NET, flows, folder / f"{run_id}.rou.xml", config)
    expected = scheduled_counts(demand_vph, profile)
    if manifest["H_scheduled"] != expected["H"] or manifest["V_scheduled"] != expected["V"]:
        raise ValueError(f"{run_id} route has the wrong directional demand")
    departures = sorted(float(v.get("depart")) for v in ET.parse(route).getroot().findall("vehicle"))
    if len(departures) != DEMAND:
        raise ValueError(f"{run_id} route contains {len(departures)} instead of {DEMAND} vehicles")
    return route, departures


GREEN_TENTHS = 10


def share_to_h_action(weight_h, weight_v):
    """H green in tenths of the cycle, proportional to non-negative weights; 5 if both are 0."""
    weight_h, weight_v = max(0.0, float(weight_h)), max(0.0, float(weight_v))
    total = weight_h + weight_v
    if total <= 0:
        return GREEN_TENTHS // 2
    return int(round(GREEN_TENTHS * weight_h / total))


def twobin_mean_state(engine, edges_row, orientations, edge_lengths_km):
    """The frozen 2bin state [K_V, K_H]: per-axis arithmetic mean of incoming-edge
    N_e / graph length (veh/km), identical to the 2bin path in choose_actions."""
    directional = {"V": [], "H": []}
    for edge in edges_row:
        directional[orientations[edge]].append(
            engine.edge.getLastStepVehicleNumber(edge) / edge_lengths_km[edge])
    return [twobin_adapter.mean_edge_density(directional[axis]) for axis in ("V", "H")]


def proportional_action(engine, edges_row, orientations, edge_lengths_km):
    """Proportional (2bin training script P0, adaptivity 1): H share = K_H / (K_H + K_V),
    using exactly the frozen 2bin state."""
    k_v, k_h = twobin_mean_state(engine, edges_row, orientations, edge_lengths_km)
    return share_to_h_action(k_h, k_v)


def build_pressure_links(engine, ids, orientations):
    """Per TLS: unique (incoming lane, outgoing lane) pairs per axis from SUMO's controlled links.
    The axis is the orientation of the incoming edge (the phase that serves the movement)."""
    links = {}
    for tid in ids:
        pairs = {"V": set(), "H": set()}
        for link in engine.trafficlight.getControlledLinks(tid):
            for in_lane, out_lane, _via in link:
                pairs[orientations[in_lane.rsplit("_", 1)[0]]].add((in_lane, out_lane))
        if not pairs["V"] or not pairs["H"]:
            raise ValueError(f"{tid}: Back-Pressure needs controlled movements on both axes")
        links[tid] = {axis: sorted(v) for axis, v in pairs.items()}
    return links


def axis_pressures(engine, pressure_links):
    """Varaiya pressure per axis: sum over served lane-to-lane movements of
    (vehicles on incoming lane - vehicles on outgoing lane), whole-lane counts."""
    cache = {}

    def count(lane):
        if lane not in cache:
            cache[lane] = engine.lane.getLastStepVehicleNumber(lane)
        return cache[lane]

    return {axis: sum(count(i) - count(o) for i, o in pairs) for axis, pairs in pressure_links.items()}


def back_pressure_action(engine, pressure_links):
    """Back-Pressure, scheme A (2bin training script P1 rule on SUMO movement pressure):
    H share = max(P_H, 0) / (max(P_H, 0) + max(P_V, 0)); 5/5 when neither pressure is positive."""
    pressure = axis_pressures(engine, pressure_links)
    return share_to_h_action(pressure["H"], pressure["V"])


RULE_POLICIES = ("Proportional", "Back-Pressure")


def choose_actions(policy, ids, lanes, edges, orientations, edge_lengths_km,
                   ppo, twobin, twobin_state_agg, twobin_state_mapping,
                   lane_lengths_km=None,
                   trace_writer=None, seed=None, second=None,
                   pressure_links=None):
    if policy == "Fixed-Time":
        return [5] * len(ids)
    if policy == "Proportional":
        return [proportional_action(libsumo, edges[rank], orientations, edge_lengths_km)
                for rank in range(len(ids))]
    if policy == "Back-Pressure":
        return [back_pressure_action(libsumo, pressure_links[tid]) for tid in ids]
    if policy not in ("PPO", "2bin"):
        raise ValueError(f"Unknown policy: {policy}")
    actions = []
    with torch.no_grad():
        for rank, tid in enumerate(ids):
            if policy == "PPO":
                observation = []
                for lane in lanes[rank]:
                    count = 0
                    for vehicle in libsumo.lane.getLastStepVehicleIDs(lane):
                        next_tls = libsumo.vehicle.getNextTLS(vehicle)
                        if next_tls and next_tls[0][2] <= 200:
                            count += 1
                    observation.append(count)
                distribution, _ = ppo[rank](torch.tensor([observation], dtype=torch.float32))
                action = int(distribution.probs.argmax(dim=1).item())
            else:
                if twobin_state_agg != "mean":
                    raise ValueError("2bin state aggregation is fixed to mean")
                # Original Net_Gen.Link_state combines all lanes on each link,
                # divides by that link's graph length, then sums N/S and E/W.
                directional = {"V": [], "H": []}
                for edge in edges[rank]:
                    directional[orientations[edge]].append(
                        libsumo.edge.getLastStepVehicleNumber(edge) / edge_lengths_km[edge])
                netgen_state = [sum(directional[axis]) for axis in ("V", "H")]
                # MacLight-benchmark deployment adapter (frozen): arithmetic mean
                # of per-edge N_e / graph length, [V,H]. See common/twobin_adapter.py.
                mean_state = [twobin_adapter.mean_edge_density(directional[axis])
                              for axis in ("V", "H")]
                counts = lengths = None
                if twobin_state_mapping == "physical_lane_density" or trace_writer is not None:
                    counts = {"V": 0, "H": 0}
                    lengths = {"V": 0.0, "H": 0.0}
                    for lane in lanes[rank]:
                        axis = orientations[lane.rsplit("_", 1)[0]]
                        counts[axis] += libsumo.lane.getLastStepVehicleNumber(lane)
                        lengths[axis] += lane_lengths_km[lane]
                if twobin_state_mapping == twobin_adapter.ADAPTER_ID:
                    state = mean_state
                elif twobin_state_mapping == "netgen_link_sum":
                    state = netgen_state
                elif twobin_state_mapping == "physical_lane_density":
                    state = [counts[axis] / lengths[axis] for axis in ("V", "H")]
                else:
                    raise ValueError(f"Unknown 2bin state mapping: {twobin_state_mapping}")
                q_values = twobin(torch.tensor([state], dtype=twobin.fc1.weight.dtype))[0]
                model_action_v = int(q_values.argmax().item())
                action = twobin_adapter.executor_action(model_action_v)
                if trace_writer is not None:
                    old_state = mean_state
                    old_action_v = int(twobin(torch.tensor([old_state], dtype=twobin.fc1.weight.dtype))
                                       .argmax(dim=1).item())
                    trace_writer.writerow({
                        "seed": seed, "time_s": second, "intersection_id": tid,
                        "H_vehicle_count": counts["H"], "V_vehicle_count": counts["V"],
                        "H_total_lane_km": lengths["H"], "V_total_lane_km": lengths["V"],
                        "k_H": state[1], "k_V": state[0],
                        "policy_input_0": state[0], "policy_input_1": state[1],
                        "q_values": json.dumps(q_values.tolist()),
                        "argmax_action": model_action_v,
                        "H_green": action, "V_green": model_action_v,
                        "old_input_0": old_state[0], "old_input_1": old_state[1],
                        "old_argmax_action": old_action_v,
                        "old_H_green": GreenSplitExecutor.EFFECTIVE_GREEN_CYCLE - old_action_v,
                    })
            actions.append(action)
    return actions


class GridlockMonitor:
    """Vehicle-weighted mean network speed over a complete rolling window."""

    def __init__(self, window_s=GRIDLOCK_WINDOW_S, threshold_kmh=GRIDLOCK_SPEED_KMH):
        self.samples = deque()
        self.vehicle_seconds = 0
        self.speed_sum_mps = 0.0
        self.window_s = window_s
        self.threshold_kmh = threshold_kmh

    def observe(self, vehicle_count, speed_sum_mps):
        self.samples.append((vehicle_count, speed_sum_mps))
        self.vehicle_seconds += vehicle_count
        self.speed_sum_mps += speed_sum_mps
        if len(self.samples) > self.window_s:
            old_count, old_speed = self.samples.popleft()
            self.vehicle_seconds -= old_count
            self.speed_sum_mps -= old_speed
        if len(self.samples) < self.window_s or self.vehicle_seconds == 0:
            return None
        mean_kmh = 3.6 * self.speed_sum_mps / self.vehicle_seconds
        return mean_kmh if mean_kmh < self.threshold_kmh else None


def evaluate(policy, seed, route, departures, output, layout, models,
             twobin_state_agg, twobin_state_mapping,
             record_latent_series=False, record_state_trace=False, record_time_series=True,
             demand_vph=None):
    ids, lanes, edges, orientations, edge_lengths_km = layout
    ppo, twobin = models
    log = output / "sumo_logs" / f"{policy}_seed_{seed}.log"
    log.parent.mkdir(parents=True, exist_ok=True)
    command = [find_sumo_binary("sumo"), "-n", str(NET), "-r", str(route),
               "--begin", "0", "--end", str(TEST_HORIZON_S), "--seed", str(seed),
               "--no-step-log", "true", "--no-warnings", "false",
               "--duration-log.statistics", "true",
               "--collision.check-junctions", str(SUMO_SETTINGS["collision_check_junctions"]).lower(),
               "--collision.action", SUMO_SETTINGS["collision_action"],
               "--max-num-teleports", str(SUMO_SETTINGS["max_num_teleports"]),
               "--time-to-teleport", str(SUMO_SETTINGS["jam_time_to_teleport_s"]),
               "--log", str(log)]
    libsumo.start(command)
    inserted = completed = inserted_analysis = completed_analysis = departure_index = 0
    scheduled_so_far = warmup_carryover = 0
    vehicle_seconds = speed_sum = delay_seconds = latent_seconds = 0.0
    analysis_vehicle_ids = set()
    gridlock_monitor = GridlockMonitor()
    termination_reason = "planned_horizon"
    termination_speed_kmh = None
    actual_end_s = TEST_HORIZON_S
    latent_series = [] if record_latent_series else None
    action_counts = [0] * 11
    action_counts_by_intersection = {tid: [0] * 11 for tid in ids}
    trace_path = output / "state_traces" / f"2bin_seed_{seed}.csv" if policy == "2bin" and record_state_trace else None
    trace_file = None
    trace_writer = None
    try:
        lane_lengths_km = None
        if policy == "2bin" and (twobin_state_mapping == "physical_lane_density" or record_state_trace):
            lane_lengths_km = {lane: libsumo.lane.getLength(lane) / 1000
                               for row in lanes for lane in row}
            if any(length <= 0 for length in lane_lengths_km.values()):
                raise ValueError("Incoming lane length must be positive")
        if trace_path is not None:
            trace_path.parent.mkdir(parents=True, exist_ok=True)
            trace_file = trace_path.open("w", newline="", encoding="utf-8")
            trace_writer = csv.DictWriter(trace_file, fieldnames=(
                "seed", "time_s", "intersection_id", "H_vehicle_count", "V_vehicle_count",
                "H_total_lane_km", "V_total_lane_km", "k_H", "k_V",
                "policy_input_0", "policy_input_1", "q_values", "argmax_action",
                "H_green", "V_green", "old_input_0", "old_input_1",
                "old_argmax_action", "old_H_green"))
            trace_writer.writeheader()
        actual_ids = list(libsumo.trafficlight.getIDList())
        if actual_ids != ids:
            raise ValueError("SUMO intersection order differs from PPO checkpoint order")
        pressure_links = (build_pressure_links(libsumo, ids, orientations)
                          if policy == "Back-Pressure" else None)
        for tid in ids:
            phases = list(libsumo.trafficlight.getAllProgramLogics(tid)[0].phases)
            if len(phases) != 2:
                raise ValueError(f"{tid} has {len(phases)} original phases, expected 2")
            if SUMO_SETTINGS.get("left_turn_signal") == "protected_G":
                # MacLight build_two_phase_states: all served-axis movements G.
                phases = [libsumo.trafficlight.Phase(p.duration, state) for p, state in
                          zip(phases, protect_green_states([p.state for p in phases]))]
            red = "r" * len(phases[0].state)
            clearance = SUMO_SETTINGS["clearance_per_transition_s"]
            logic = libsumo.trafficlight.Logic("run1_eval", 0, 0, phases + (
                [libsumo.trafficlight.Phase(1, red)] if clearance > 0 else []))
            libsumo.trafficlight.setProgramLogic(tid, logic)
            libsumo.trafficlight.setProgram(tid, "run1_eval")
        executor = GreenSplitExecutor(
            libsumo, [SimpleNamespace(id=tid) for tid in ids],
            green_cycle_s=(FIXED_TIME_GREEN_CYCLE_S if policy == "Fixed-Time"
                           else SUMO_SETTINGS["effective_green_cycle_s"]),
            clearance_s=SUMO_SETTINGS["clearance_per_transition_s"])
        recorder = (TimeSeriesRecorder(policy, seed, WARMUP_S, executor.green_cycle_s)
                    if record_time_series else None)
        green = GreenTimeRecorder(policy, seed, ids, WARMUP_S, demand_vph,
                                  GreenSplitExecutor.H_PHASE, GreenSplitExecutor.V_PHASE)
        actions = [5] * len(ids)
        for second in range(TEST_HORIZON_S):
            if second % executor.physical_cycle_s == 0:
                actions = choose_actions(policy, ids, lanes, edges, orientations,
                                         edge_lengths_km, ppo, twobin, twobin_state_agg,
                                         twobin_state_mapping,
                                         lane_lengths_km, trace_writer, seed, second,
                                         pressure_links=pressure_links)
                green.on_decision(second, actions, executor)
                if second >= WARMUP_S:
                    for tid, action in zip(ids, actions):
                        action_counts[action] += 1
                        action_counts_by_intersection[tid][action] += 1
            executor.before_step(actions)
            green.on_step(second, executor)
            libsumo.simulationStep()
            departed = len(libsumo.simulation.getDepartedIDList())
            arrived = len(libsumo.simulation.getArrivedIDList())
            inserted += departed
            completed += arrived
            while departure_index < len(departures) and departures[departure_index] < second + 1:
                departure_index += 1
            scheduled_so_far = departure_index
            latent = max(0, scheduled_so_far - inserted)
            if latent_series is not None:
                latent_series.append((second + 1, latent))
            vehicles = libsumo.vehicle.getIDList()
            speeds = [max(0.0, libsumo.vehicle.getSpeed(vehicle)) for vehicle in vehicles]
            if recorder is not None:
                recorder.record(second + 1, scheduled_so_far, inserted, completed, departed, arrived,
                                latent, speeds, CONFIG.speed_mps, actions,
                                len(libsumo.simulation.getCollisions()),
                                libsumo.simulation.getStartingTeleportNumber())
            if second + 1 == WARMUP_S:
                warmup_carryover = len(vehicles)
            if second < WARMUP_S:
                continue
            inserted_analysis += departed
            completed_analysis += arrived
            latent_seconds += latent
            vehicle_seconds += len(vehicles)
            analysis_vehicle_ids.update(vehicles)
            step_speed_sum = 0.0
            for speed in speeds:
                speed_sum += speed
                step_speed_sum += speed
                delay_seconds += max(0.0, 1.0 - speed / CONFIG.speed_mps)
            termination_speed_kmh = gridlock_monitor.observe(len(vehicles), step_speed_sum)
            if termination_speed_kmh is not None:
                termination_reason = "gridlock_mean_speed_below_1_kmh"
                actual_end_s = second + 1
                break
    finally:
        if trace_file is not None:
            trace_file.close()
        libsumo.close()
    text = log.read_text(encoding="utf-8", errors="replace")
    latent_series_csv = None
    if latent_series is not None:
        latent_series_csv = output / "latent_series" / f"{policy}_seed_{seed}.csv"
        latent_series_csv.parent.mkdir(parents=True, exist_ok=True)
        with latent_series_csv.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.writer(handle)
            writer.writerow(("time_seconds", "latent_demand_veh"))
            writer.writerows(latent_series)
    collision_match = re.findall(r"Teleports:\s*(\d+)\s*\(Collisions:\s*(\d+)\b", text)
    total_teleports, collisions = map(int, collision_match[-1]) if collision_match else (0, 0)
    teleport_events = []
    for line in text.splitlines():
        if "Teleporting vehicle " not in line or "ends teleporting" in line:
            continue
        time_match = re.search(r"\btime=([0-9]+(?:\.[0-9]+)?)", line)
        if time_match and WARMUP_S <= float(time_match.group(1)) < actual_end_s:
            teleport_events.append(line)
    analysis_collisions = sum("junction collision" in line for line in teleport_events)
    jam_teleports = sum("waited too long" in line for line in teleport_events)
    # collision.action=warn: vehicles keep driving through each other, so SUMO
    # repeats the warning every second while a pair overlaps. Count both the
    # warnings and the distinct vehicle pairs (the comparable "collisions").
    warn_events, warn_pairs = 0, set()
    for line in text.splitlines():
        if "junction collision" not in line or "Teleporting vehicle " in line:
            continue
        time_match = re.search(r"\btime=([0-9]+(?:\.[0-9]+)?)", line)
        pair = re.search(r"Vehicle '([^']+)'; junction collision with vehicle '([^']+)'", line)
        if time_match and pair and WARMUP_S <= float(time_match.group(1)) < actual_end_s:
            warn_events += 1
            warn_pairs.add(tuple(sorted(pair.groups())))
    analysis_seconds = actual_end_s - WARMUP_S
    if analysis_seconds <= 0:
        raise ValueError("Evaluation ended before the analysis window began")
    result = {
        "policy": policy, "seed": seed, "route_sha256": sha256(route),
        "warmup_s": WARMUP_S, "planned_end_s": TEST_HORIZON_S,
        "actual_end_s": actual_end_s, "analysis_seconds": analysis_seconds,
        "termination_reason": termination_reason,
        "gridlock_detected": termination_reason != "planned_horizon",
        "termination_rolling_speed_kmh": termination_speed_kmh,
        "total_travel_time_veh_h": vehicle_seconds / 3600,
        "average_network_accumulation_veh": vehicle_seconds / analysis_seconds,
        "average_network_speed_kmh": 3.6 * speed_sum / vehicle_seconds if vehicle_seconds else 0,
        "average_delay_s_per_analysis_vehicle": (delay_seconds / len(analysis_vehicle_ids)
                                                   if analysis_vehicle_ids else 0),
        "analysis_vehicle_count": len(analysis_vehicle_ids),
        "average_latent_demand_veh": latent_seconds / analysis_seconds,
        "throughput_veh_h": completed_analysis * 3600 / analysis_seconds,
        "scheduled": DEMAND, "scheduled_by_termination": scheduled_so_far,
        "inserted": inserted, "inserted_analysis": inserted_analysis,
        "completed": completed, "completed_analysis": completed_analysis,
        "warmup_carryover": warmup_carryover,
        "pending": scheduled_so_far - inserted,
        "future_scheduled": DEMAND - scheduled_so_far,
        "collision_action": SUMO_SETTINGS["collision_action"],
        "junction_collisions": (analysis_collisions if SUMO_SETTINGS["collision_action"] == "teleport"
                                else len(warn_pairs)),
        "junction_collision_warnings": warn_events,
        "junction_collisions_full_run": collisions,
        "total_teleports": len(teleport_events),
        "total_teleports_full_run": total_teleports,
        "collision_teleports": analysis_collisions,
        "jam_teleports": jam_teleports,
        "other_teleports": len(teleport_events) - analysis_collisions,
        "action_counts": action_counts,
        "action_counts_by_intersection": action_counts_by_intersection,
        "green_time": green.summary(),
        "green_time_csv": str(green.write(output)),
        "sumo_log": str(log),
        "state_trace_csv": str(trace_path) if trace_path else None,
        "latent_series_csv": str(latent_series_csv) if latent_series_csv else None,
    }
    if recorder is not None:
        series_path = recorder.write(output)
        result["time_series_csv"] = str(series_path)
        result["time_series_check"] = check_against_summary(series_path, result)
        if result["time_series_check"]["status"] != "ok":
            print(f"[warning] time series disagrees with summary for {policy} seed {seed}: "
                  f"{result['time_series_check']['mismatches']}", flush=True)
    return result


def main():
    global NET, DEMAND, TEST_HORIZON_S, FIXED_TIME_GREEN_CYCLE_S
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", nargs="+", type=int, default=list(range(1000, 1010)))
    parser.add_argument("--run", choices=RUN_SPECS, default="Run1")
    parser.add_argument("--surge-vph", type=int, default=None,
                        help="Run0 only: V demand during the surge (default 8000 veh/h)")
    parser.add_argument("--surge-minutes", type=float, default=None,
                        help="Run0 only: surge length from 1800 s (default 30 min)")
    parser.add_argument("--run0-h-vph", type=int, default=None,
                        help="Run0 only: constant H demand (default 1000 veh/h)")
    parser.add_argument("--run0-v-base-vph", type=int, default=None,
                        help="Run0 only: V demand before and after the surge (default 1000 veh/h)")
    parser.add_argument("--twobin-state-agg", choices=("mean",), default="mean")
    parser.add_argument("--twobin-state-mapping",
                        choices=(twobin_adapter.ADAPTER_ID, "netgen_link_sum", "physical_lane_density"),
                        default=twobin_adapter.ADAPTER_ID,
                        help="Formal default is the frozen MacLight mean-edge-density adapter; "
                             "the other two are historical Net_Gen diagnostics only")
    parser.add_argument("--t2-center-block-m", type=int,
                        help="Length of the central T2 block in both axes (required for Run3)")
    parser.add_argument("--policies", nargs="+",
                        choices=("PPO", "2bin", "Fixed-Time", "Proportional", "Back-Pressure"),
                        default=("PPO", "2bin", "Fixed-Time"))
    parser.add_argument("--output", type=Path)
    parser.add_argument("--resume", action="store_true",
                        help="Continue an interrupted evaluation from existing results.json")
    parser.add_argument("--record-latent-series", action="store_true")
    parser.add_argument("--record-state-trace", action="store_true")
    parser.add_argument("--no-time-series", action="store_true",
                        help="Skip the per-second time series (recorded by default)")
    parser.add_argument("--no-time-series-plots", action="store_true",
                        help="Write time-series CSVs but no PNG plots")
    parser.add_argument("--demand-vph", nargs=2, type=int, metavar=("H", "V"),
                        help="Override the run's static demand (veh/h per axis), keeping its topology; "
                             "e.g. --run Run1 --demand-vph 4000 4000 for a 8000 veh/h balanced test")
    parser.add_argument("--collision-action", choices=("teleport", "warn"),
                        help="Override the cfg collision.action for this evaluation only; 'warn' records "
                             "junction collisions without teleporting the vehicles")
    parser.add_argument("--ppo-checkpoint", default=str(PPO_V2_DEFAULT),
                        help="IPPO schedule-v2 checkpoint (best.pt); 'legacy' = old 2000-episode model")
    parser.add_argument("--allow-ppo-contract-mismatch", action="store_true",
                        help="Evaluate a PPO trained under another signal contract (e.g. 10 s cycle) "
                             "as an out-of-contract frozen policy; recorded in metadata")
    parser.add_argument("--green-cycle-s", type=int, default=None,
                        help="Green cycle for every controller (multiple of 10; action a gives H = a x cycle/10 s). "
                             "Default: cfg effective_green_cycle_s (10 s). Fixed-Time follows it unless "
                             "--fixed-time-cycle-s is given. A PPO trained on another cycle is refused "
                             "unless --allow-ppo-contract-mismatch.")
    parser.add_argument("--fixed-time-cycle-s", type=int, default=None,
                        help="Fixed-Time 5/5 green cycle (default: --green-cycle-s, else cfg 10 s; multiple of 10)")
    parser.add_argument("--horizon-s", type=int, default=TEST_HORIZON_S,
                        help="Diagnostic override; formal evaluations use 7200 s")
    args = parser.parse_args()
    if args.horizon_s <= WARMUP_S:
        parser.error("Horizon must exceed the 900 s warm-up")
    TEST_HORIZON_S = args.horizon_s
    if args.collision_action is not None:
        SUMO_SETTINGS["collision_action"] = args.collision_action
    if args.green_cycle_s is not None:
        if args.green_cycle_s <= 0 or args.green_cycle_s % 10:
            parser.error("--green-cycle-s must be a positive multiple of 10")
        if SUMO_SETTINGS["clearance_per_transition_s"] != 0:
            parser.error("--green-cycle-s assumes the no-clearance contract (clearance_per_transition_s 0)")
        SUMO_SETTINGS["effective_green_cycle_s"] = args.green_cycle_s
        SUMO_SETTINGS["physical_cycle_s"] = args.green_cycle_s
    if args.fixed_time_cycle_s is not None:
        if args.fixed_time_cycle_s <= 0 or args.fixed_time_cycle_s % 10:
            parser.error("--fixed-time-cycle-s must be a positive multiple of 10")
        FIXED_TIME_GREEN_CYCLE_S = args.fixed_time_cycle_s
    elif args.green_cycle_s is not None:
        FIXED_TIME_GREEN_CYCLE_S = args.green_cycle_s
    spec = dict(RUN_SPECS[args.run])
    if args.demand_vph is not None and spec.get("profile"):
        parser.error(f"{args.run} has a time-varying demand profile; --demand-vph does not apply")
    run0_opts = (args.surge_vph, args.surge_minutes, args.run0_h_vph, args.run0_v_base_vph)
    if any(o is not None for o in run0_opts) and args.run != "Run0":
        parser.error("--surge-vph/--surge-minutes/--run0-h-vph/--run0-v-base-vph only apply to Run0")
    if args.run == "Run0" and any(o is not None for o in run0_opts):
        (b0, e0, base), (sb, se, rate), _tail = spec["profile"]["V"]
        h_rate = spec["profile"]["H"][0][2] if args.run0_h_vph is None else args.run0_h_vph
        base = base if args.run0_v_base_vph is None else args.run0_v_base_vph
        rate = rate if args.surge_vph is None else args.surge_vph
        se = se if args.surge_minutes is None else sb + int(args.surge_minutes * 60)
        if min(h_rate, base, rate) <= 0 or se <= sb:
            parser.error("Run0 demand rates and --surge-minutes must be positive")
        spec["profile"] = {"H": [(0, None, h_rate)],
                           "V": [(b0, e0, base), (sb, se, rate), (se, None, base)]}
        spec["skew"] = f"H{h_rate}_V{base}-{rate}-{base}_{(se - sb) // 60}min"
    if args.demand_vph is not None:
        if min(args.demand_vph) <= 0:
            parser.error("--demand-vph values must be positive")
        h, v = args.demand_vph
        spec.update(demand_vph={"H": h, "V": v}, intensity=f"{h + v}vph",
                    skew="Balanced" if h == v else f"Asymmetric_H{h}_V{v}",
                    demand_override=True)
    demand_tag = (f"_{sum(spec['demand_vph'].values())}vph" if spec.get("demand_override") else "")
    output = (args.output or ROOT / (f"artifacts/{args.run.lower()}{demand_tag}_eval_protectedG_noclear_"
                                     f"ft{FIXED_TIME_GREEN_CYCLE_S}_2h_warmup900")).resolve()
    output.mkdir(parents=True, exist_ok=True)
    profile = resolve_profile(spec.get("profile"), TEST_HORIZON_S)
    if profile is not None:
        # Time-averaged rates over the horizon (used for summaries and the demand H share).
        spec["demand_vph"] = {axis: round(sum(rate * (end - begin) for begin, end, rate in segs) / TEST_HORIZON_S)
                              for axis, segs in profile.items()}
    DEMAND = sum(scheduled_counts(spec["demand_vph"], profile).values())
    if spec["topology"] == "T2":
        if args.t2_center_block_m is None:
            parser.error(f"{args.run} (T2) requires --t2-center-block-m because the plan does not specify a length")
        NET = generate_network(output / "network", replace(CONFIG, center_block_m=args.t2_center_block_m))
    layout = lane_and_edge_layout(output)
    ppo_checkpoint = None
    if "PPO" in args.policies and args.ppo_checkpoint == "legacy":
        parser.error("the legacy PPO (12 s, permissive g, all-red) cannot be evaluated under the current contract")
    if "PPO" in args.policies and args.ppo_checkpoint != "legacy":
        ppo_checkpoint = Path(args.ppo_checkpoint).resolve()
        if not ppo_checkpoint.exists():
            parser.error(f"PPO checkpoint not found: {ppo_checkpoint}")
    models = load_policies(ppo_checkpoint, args.allow_ppo_contract_mismatch)
    results_path = output / "results.json"
    results = json.loads(results_path.read_text(encoding="utf-8")) if args.resume and results_path.exists() else []
    completed_keys = {(row["seed"], row["policy"]) for row in results}
    if len(completed_keys) != len(results):
        raise ValueError("Existing results contain duplicate seed/policy pairs")
    expected_keys = {(seed, policy) for seed in args.seeds for policy in args.policies}
    if not completed_keys.issubset(expected_keys):
        raise ValueError("Existing results do not match the requested seeds and policies")
    for seed in args.seeds:
        route, departures = generate_route(output, seed, args.run, spec["demand_vph"], profile)
        for policy in args.policies:
            if (seed, policy) in completed_keys:
                if next(row for row in results if (row["seed"], row["policy"]) == (seed, policy))["route_sha256"] != sha256(route):
                    raise ValueError(f"Resume route changed for seed {seed}, policy {policy}")
                continue
            result = evaluate(policy, seed, route, departures, output, layout, models,
                              twobin_state_agg=args.twobin_state_agg,
                              twobin_state_mapping=args.twobin_state_mapping,
                              record_latent_series=args.record_latent_series,
                              record_state_trace=args.record_state_trace,
                              record_time_series=not args.no_time_series,
                              demand_vph=spec["demand_vph"])
            results.append(result)
            results_path.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
            print(json.dumps({k: result[k] for k in ("policy", "seed", "total_travel_time_veh_h",
                                                   "throughput_veh_h", "junction_collisions")}), flush=True)
    time_series_aggregates = ({} if args.no_time_series else
                              aggregate(output, plots=not args.no_time_series_plots))
    if ppo_checkpoint is not None:
        bundle = load_ppo_v2_bundle(ppo_checkpoint, args.allow_ppo_contract_mismatch)
        computation_path = ppo_checkpoint.parent / "computation.json"
        computation = (json.loads(computation_path.read_text(encoding="utf-8"))
                       if computation_path.exists() else {})
        ppo_meta = {"type": "ippo_schedule_v2", "checkpoint": str(ppo_checkpoint),
                    "checkpoint_sha256": sha256(ppo_checkpoint), "episode": bundle["episode"],
                    "model_seed": bundle["model_seed"], "status": bundle["status"],
                    "train_demand_vph": bundle.get("train_demand_vph", {"H": 2000, "V": 2000}),
                    "signal_contract": bundle["signal_contract"],
                    "evaluation_signal_contract": bundle["evaluation_signal_contract"],
                    "out_of_contract": bundle["out_of_contract"]}
        ppo_training = {"wall_time_s": computation.get("training_wall_s"),
                        "validation_wall_time_s": computation.get("validation_wall_s"),
                        "episodes": computation.get("episodes"),
                        "network_rounds": computation.get("network_rounds"),
                        "local_transitions": computation.get("local_transitions"),
                        "wall_time_source": str(computation_path), "training_gflops": None,
                        "gflops_status": "not profiled"}
    else:
        training_time_match = (re.findall(r"Total time taken:\s*([0-9.]+)",
                                          PPO_TRAIN_LOG.read_text(encoding="utf-8"))
                               if "PPO" in args.policies else [])
        ppo_meta = {"type": "legacy_libsignal_out_of_contract", "episode": 2000,
                    "checkpoint_sha256": ({str(rank): sha256(PPO_DIR / f"2000_{rank}.pt") for rank in range(16)}
                                          if "PPO" in args.policies else None)}
        ppo_training = {"wall_time_s": float(training_time_match[-1]) if training_time_match else None,
                        "wall_time_source": str(PPO_TRAIN_LOG), "training_gflops": None,
                        "gflops_status": "not profiled during original training"}
    metadata = {
        "scenario": (f"{args.run}_{spec['topology']}_{spec['intensity']}_{spec['skew']}" if profile else
                     f"L6_{args.run}_{spec['topology']}_{spec['intensity']}_{spec['skew']}_Static"),
        "demand_profile_vph": ({axis: [{"begin_s": b, "end_s": e, "vph": r} for b, e, r in segs]
                                for axis, segs in profile.items()} if profile else None),
        "topology": spec["topology"], "t2_center_block_m": args.t2_center_block_m,
        "demand_override": bool(spec.get("demand_override")),
        "plan_demand_vph": RUN_SPECS[args.run]["demand_vph"],
        "horizon_s": TEST_HORIZON_S,
        "warmup_s": WARMUP_S,
        "analysis_start_s": WARMUP_S,
        "planned_analysis_duration_s": TEST_HORIZON_S - WARMUP_S,
        "gridlock_check": {"metric": "vehicle-second weighted network mean speed",
                           "rolling_window_s": GRIDLOCK_WINDOW_S,
                           "threshold_kmh": GRIDLOCK_SPEED_KMH,
                           "active_after_warmup_only": True},
        "demand_vph": spec["demand_vph"], "test_seeds": args.seeds,
        "total_scheduled": DEMAND,
        "policies": args.policies, "intersection_ids": layout[0],
        "tls_xy": {j.get("id"): [float(j.get("x")), float(j.get("y"))]
                   for j in ET.parse(NET).getroot().findall("junction") if j.get("id") in set(layout[0])},
        "latent_series_recorded": args.record_latent_series,
        "time_series": None if args.no_time_series else {
            "per_run_csv": "time_series/<policy>_seed_<seed>.csv (every second, full horizon, is_warmup flag)",
            "aggregate_csv": time_series_aggregates,
            "aggregation": "mean/min/max over seeds per second, post-warm-up rows only (t > warmup_s)",
            "columns": "see common/time_series.py COLUMNS",
        },
        "twobin_state_trace_recorded": args.record_state_trace,
        "network_file": str(NET), "network_sha256": sha256(NET),
        "ppo_checkpoint": ppo_meta,
        "twobin_checkpoint": str(TWOBIN_MODEL), "twobin_checkpoint_sha256": sha256(TWOBIN_MODEL),
        "vehicle_type": {"id": "car", "carFollowModel": "IDM", "accel": 2.6,
                         "decel": 4.5, "sigma": 0.5, "length": 5.0, "minGap": 2.5,
                         "maxSpeed": CONFIG.speed_mps, "vClass": "passenger"},
        "simulator_teleport": {
            "collision_check_junctions": SUMO_SETTINGS["collision_check_junctions"],
            "collision_action": SUMO_SETTINGS["collision_action"],
            "max_num_teleports": SUMO_SETTINGS["max_num_teleports"],
            "time_to_teleport_s": SUMO_SETTINGS["jam_time_to_teleport_s"],
        },
        "control": {
            "signal_states": SUMO_SETTINGS.get("left_turn_signal", "source_net"),
            "clearance_per_transition_s": SUMO_SETTINGS["clearance_per_transition_s"],
            "RL_and_2bin": (f"action a in 0..10: H = a x {SUMO_SETTINGS['effective_green_cycle_s'] // 10} s, "
                            f"V = {SUMO_SETTINGS['effective_green_cycle_s']} s - H; "
                            f"{SUMO_SETTINGS['effective_green_cycle_s']} s green cycle"),
            "Fixed-Time": f"action 5 on a {FIXED_TIME_GREEN_CYCLE_S} s green cycle",
        },
        "fixed_time": {"action": 5, "green_cycle_s": FIXED_TIME_GREEN_CYCLE_S,
                       "H_green_s": FIXED_TIME_GREEN_CYCLE_S // 2,
                       "V_green_s": FIXED_TIME_GREEN_CYCLE_S // 2},
        "primary_response_variables": [
            "total_travel_time_veh_h", "average_network_speed_kmh",
            "average_delay_s_per_analysis_vehicle", "average_latent_demand_veh",
            "throughput_veh_h", "training_wall_time_s", "training_gflops",
        ],
        "training_computation": {
            "PPO": ppo_training,
            "2bin": {"wall_time_s": None, "training_gflops": None,
                     "status": "historical checkpoint has no verified training-time or FLOP record"},
            "Fixed-Time": {"wall_time_s": None, "training_gflops": None,
                           "status": "not applicable: no model training"},
            "Proportional": {"wall_time_s": None, "training_gflops": None,
                             "status": "not applicable: no model training"},
            "Back-Pressure": {"wall_time_s": None, "training_gflops": None,
                              "status": "not applicable: no model training"},
        },
        "rule_policies": {
            "Proportional": "2bin script P0 (adaptivity 1): H tenths = round(10*K_H/(K_H+K_V)) on the frozen "
                            "2bin state (mean incoming-edge density); 5 if both are 0",
            "Back-Pressure": "scheme A (2bin script P1 rule on SUMO movement pressure): per axis "
                             "P = sum over unique controlled (in lane, out lane) pairs of whole-lane vehicle "
                             "counts in - out; H tenths = round(10*max(P_H,0)/(max(P_H,0)+max(P_V,0))); "
                             "5 if neither is positive",
        },
        "ppo_observation": "8 incoming lane vehicle counts within 200m of next TLS, LibSignal order",
        "twobin_observation": {
            twobin_adapter.ADAPTER_ID: "mean over incoming edges of edge vehicle_count / graph edge length (km), [V,H]",
            "netgen_link_sum": "sum of incoming link vehicle_count / Net_Gen graph link length (km), [V,H]",
            "physical_lane_density": "raw incoming directional vehicle count / total incoming lane length (km), [V,H]",
        }[args.twobin_state_mapping],
        "twobin_state_mapping": args.twobin_state_mapping,
        "twobin_state_aggregation": {
            twobin_adapter.ADAPTER_ID: "arithmetic mean of per-edge densities",
            "netgen_link_sum": "sum of per-link densities",
            "physical_lane_density": "total vehicles / total lane-km (lane-length-weighted mean)",
        }[args.twobin_state_mapping],
        "twobin_adapter_contract": (twobin_adapter.CONTRACT
                                    if args.twobin_state_mapping == twobin_adapter.ADAPTER_ID else None),
        "twobin_action": "raw model action denotes V green seconds; executor H=10-raw_action",
        "metrics": {
            "TTT": "sum of active vehicles each analysis second / 3600 (veh*h)",
            "accumulation": "time-average active vehicle count during analysis (veh)",
            "speed": "vehicle-second weighted average of vehicle speed during analysis (km/h)",
            "delay": "sum max(0, 1 - speed/freeflow_speed) per vehicle-second / distinct vehicles observed during analysis (s/vehicle)",
            "latent": "time average of cumulative scheduled departures minus actual insertions during analysis",
            "throughput": "arrivals during analysis / actual analysis duration in hours (veh/h)",
            "counts": "scheduled is the full route plan; inserted/completed are cumulative to termination; inserted_analysis/completed_analysis exclude warm-up; pending is due by termination but not inserted; future_scheduled is scheduled after early termination",
            "collision_and_teleport_counts": "primary counters include events during analysis only; full-run totals are separate",
        },
    }
    (output / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
