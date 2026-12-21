"""Repeatable no-training T1 traffic diagnostics for both signal clocks."""
import argparse
import json
import random
import re
import sys
from pathlib import Path
from types import SimpleNamespace

import libsumo

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scenario.network_generator import find_sumo_binary
from world.green_split import GreenSplitExecutor


NETWORK = ROOT / 'data/tsc2bin/canonical_netgen_4x4/canonical_netgen_4x4.net.xml'
ROUTES = ROOT / 'data/tsc2bin/canonical_netgen_4x4/T1_M_B_Static.rou.xml'
OUT = ROOT / 'artifacts/netgen_integration/clearance_diagnostic'
SUMO_SETTINGS = json.loads((ROOT / 'configs/sim/sumo_netgen_t1.cfg').read_text(encoding='utf-8'))


def action_at(name, cycle):
    if name == 'fixed_5_5':
        return 5
    if name == 'zero_ten':
        return 0
    if name == 'ten_zero':
        return 10
    if name == 'random':
        return random.Random(42 + cycle).randrange(11)
    raise ValueError(name)


def run(mode, name, horizon):
    path = OUT / f'{mode}_{name}_{horizon}.log'
    libsumo.start([find_sumo_binary('sumo'), '-n', str(NETWORK), '-r', str(ROUTES),
                   '--begin', '0', '--end', str(horizon), '--seed', '42',
                   '--no-step-log', 'true', '--duration-log.statistics', 'true',
                   '--collision.check-junctions', 'true', '--collision.action', 'teleport',
                   '--max-num-teleports', str(SUMO_SETTINGS['max_num_teleports']),
                   '--time-to-teleport', str(SUMO_SETTINGS['jam_time_to_teleport_s']),
                   '--log', str(path)])
    inserted = completed = 0
    timing_errors = 0
    try:
        tids = list(libsumo.trafficlight.getIDList())
        if len(tids) != 16:
            raise AssertionError(f'expected 16 intersections, got {len(tids)}')
        if mode == 'after':
            for tid in tids:
                phases = list(libsumo.trafficlight.getAllProgramLogics(tid)[0].phases)
                if len(phases) != 2:
                    raise AssertionError(f'{tid}: expected 2 green phases')
                red = 'r' * len(phases[0].state)
                libsumo.trafficlight.setProgramLogic(
                    tid, libsumo.trafficlight.Logic('clearance_diagnostic', 0, 0,
                                                    phases + [libsumo.trafficlight.Phase(1, red)]))
                libsumo.trafficlight.setProgram(tid, 'clearance_diagnostic')
            executor = GreenSplitExecutor(libsumo, [SimpleNamespace(id=tid) for tid in tids])
            cycle_length = 12
        elif mode == 'before':
            cycle_length = 10
        else:
            raise ValueError(mode)
        for second in range(horizon):
            cycle, offset = divmod(second, cycle_length)
            action = action_at(name, cycle)
            if mode == 'after':
                executor.before_step([action] * len(tids))
                expected = executor.log_rows[-1]['physical_phase']
            else:
                # Reproduce the original V-first, no-clearance two-bin clock.
                # The requested action is H seconds; V receives 10-H seconds.
                expected = 0 if offset < 10 - action else 1
                for tid in tids:
                    libsumo.trafficlight.setPhase(tid, expected)
                    libsumo.trafficlight.setPhaseDuration(tid, 2)
            libsumo.simulationStep()
            inserted += len(libsumo.simulation.getDepartedIDList())
            completed += len(libsumo.simulation.getArrivedIDList())
            for tid in tids:
                if libsumo.trafficlight.getPhase(tid) != expected:
                    timing_errors += 1
                if mode == 'after' and expected == GreenSplitExecutor.ALL_RED_PHASE:
                    state = libsumo.trafficlight.getRedYellowGreenState(tid)
                    if not state or set(state) != {'r'}:
                        timing_errors += 1
    finally:
        libsumo.close()
    log = path.read_text(encoding='utf-8', errors='replace')
    collision_teleports = len(re.findall(r'Teleporting vehicle .*junction collision', log))
    total_teleports = re.findall(r'Teleports:\s*(\d+)', log)
    collisions = re.findall(r'Teleports:\s*\d+\s*\(Collisions:\s*(\d+)\)', log)
    return {'mode': mode, 'sequence': name, 'horizon_s': horizon,
            'physical_cycle_s': cycle_length, 'junction_collisions': int(collisions[-1]) if collisions else collision_teleports,
            'collision_induced_teleports': collision_teleports,
            'total_teleports': int(total_teleports[-1]) if total_teleports else 0,
            'completed_trips': completed, 'inserted_vehicles': inserted,
            'pending_vehicles': 4000 - inserted, 'timing_errors': timing_errors,
            'log': str(path.relative_to(ROOT))}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--horizons', nargs='+', type=int, default=[300, 3600])
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    rows = []
    for horizon in args.horizons:
        for name in ('fixed_5_5', 'zero_ten', 'ten_zero', 'random'):
            for mode in ('before', 'after'):
                row = run(mode, name, horizon)
                rows.append(row)
                print(json.dumps(row), flush=True)
    comparison = OUT / 'comparison.json'
    existing = json.loads(comparison.read_text(encoding='utf-8')) if comparison.exists() else []
    by_key = {(r['mode'], r['sequence'], r['horizon_s']): r for r in existing + rows}
    comparison.write_text(json.dumps(list(by_key.values()), indent=2) + '\n', encoding='utf-8')


if __name__ == '__main__':
    main()
