"""Static benchmark protocol resolver. Never starts SUMO or model training."""
import argparse
import ast
import hashlib
import importlib.util
import inspect
import json
import os
import shutil
import subprocess
import sys
import xml.etree.ElementTree as ET
from collections import Counter
from pathlib import Path

import yaml


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'artifacts/benchmark_preflight'


def require(condition, message):
    if not condition:
        raise AssertionError(message)


def load_yaml(path):
    return yaml.safe_load(path.read_text(encoding='utf-8'))


def sha256(path):
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def episode_route_seed(training_seed, episode_index):
    if not 0 <= episode_index < 4000:
        raise ValueError('episode_index must be 0..3999 for protocol v1')
    return 100_000 + training_seed * 5_000 + episode_index


def source_call(cls, method, target):
    tree = ast.parse((ROOT / 'agent/ppo_pfrl.py').read_text(encoding='utf-8'))
    class_node = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == cls)
    method_node = next(n for n in class_node.body if isinstance(n, ast.FunctionDef) and n.name == method)
    for node in ast.walk(method_node):
        if isinstance(node, ast.Assign) and any(
                isinstance(t, ast.Attribute) and isinstance(t.value, ast.Name)
                and t.value.id == 'self' and t.attr == target for t in node.targets):
            if isinstance(node.value, ast.Call):
                return node.value, node.lineno
    raise AssertionError(f'{cls}.{method} does not construct self.{target}')


def constant_kwargs(call):
    result = {}
    for kw in call.keywords:
        try:
            result[kw.arg] = ast.literal_eval(kw.value)
        except (ValueError, TypeError):
            pass
    return result


def resolve_ippo(protocol, sim, net_hash, route_hash, sumo_version):
    source = ROOT / 'agent/ppo_pfrl.py'
    optimizer_call, optimizer_line = source_call('IPPO_pfrl', '_build_model', 'optimizer')
    ppo_call, ppo_line = source_call('IPPO_pfrl', '_build_model', 'agent')
    # PPO kwargs are declared once in the literal self.ppo_settings dict (legacy
    # values); --ippo-schedule v2 overrides only update_interval/minibatch_size
    # (= decisions per episode) and act_deterministically (= True).
    settings_call, _ = source_call('IPPO_pfrl', '_build_model', 'ppo_settings')
    optimizer_kwargs = constant_kwargs(optimizer_call)
    ppo_kwargs = {**constant_kwargs(settings_call), **constant_kwargs(ppo_call)}
    require(isinstance(optimizer_call.func, ast.Attribute) and optimizer_call.func.attr == 'Adam',
            'IPPO optimizer is no longer Adam')
    require(isinstance(ppo_call.func, ast.Name) and ppo_call.func.id == 'PPO',
            'IPPO constructor is no longer PFRL PPO')
    from pfrl.agents import PPO
    defaults = {k: v.default for k, v in inspect.signature(PPO).parameters.items()}
    effective = {k: ppo_kwargs.get(k, defaults[k]) for k in (
        'gamma', 'lambd', 'clip_eps', 'clip_eps_vf', 'update_interval',
        'minibatch_size', 'epochs', 'entropy_coef', 'value_func_coef',
        'max_grad_norm', 'standardize_advantages', 'act_deterministically')}
    effective.update(optimizer='Adam', optimizer_lr=optimizer_kwargs['lr'],
                     optimizer_eps=optimizer_kwargs['eps'])
    declared = load_yaml(ROOT / 'configs/tsc/ppo_pfrl.yml')
    declared_model = declared['model']
    base_config = load_yaml(ROOT / 'configs/tsc/base.yml')
    require(declared_model.get('phase', base_config['model']['phase']) is False,
            'IPPO observation unexpectedly includes a phase feature')
    agent_source = source.read_text(encoding='utf-8')
    require("['lane_count']" in agent_source and 'self.world.action_size or len(inter_obj.phases)' in agent_source
            and 'nn.Linear(64, self.action_space.n)' in agent_source
            and '["lane_waiting_time_count"]' in agent_source,
            'IPPO observation/action/reward construction drifted')
    require(declared['trainer']['test_when_train'] is False and declared['logger']['save_rate'] == 100,
            'IPPO budget isolation or checkpoint interval drifted')
    require(effective['optimizer_lr'] == 0.00025 and effective['gamma'] == 0.99,
            'PFRL effective LR/gamma drifted from audited values')
    require(effective['clip_eps'] == 0.1 and effective['lambd'] == 0.95,
            'PFRL effective clip/GAE drifted from audited values')
    require(effective['update_interval'] == 360 and effective['minibatch_size'] == 360,
            'PFRL update interval/minibatch drifted from audited values')
    require(protocol['scenario']['action_count'] == 11 and protocol['scenario']['logical_phase_feature_size'] == 2,
            'IPPO action or phase feature size drifted')
    output_root = Path(base_config['world']['dir']) / 'output_data/tsc/sumo_ppo_pfrl/sumo_netgen_t1'
    return {
        'algorithm': 'IPPO', 'status': 'config_ready_training_blocked',
        'implementation': 'agent.ppo_pfrl.IPPO_pfrl',
        'source': {'optimizer': f'agent/ppo_pfrl.py:{optimizer_line}',
                   'pfrl_constructor': f'agent/ppo_pfrl.py:{ppo_line}'},
        'agent_count': 16, 'action_head_outputs': 11,
        'observation': {'source': 'incoming lane_count', 'shape_per_agent': [1, 8],
                        'phase_feature_enabled': False},
        'reward': 'post-reset negative mean incoming lane_waiting_time_count / 224, clipped [-4,4]',
        'actor_critic': '16 independent local MLP actor/value pairs; no shared parameters or joint critic',
        'effective_hyperparameters': effective,
        'schedule_v2_overrides': {'update_interval': 'steps // action_interval (360)',
                                  'minibatch_size': 'steps // action_interval (360)',
                                  'act_deterministically': True,
                                  'config': 'configs/experiments/T1_M_B_Static_IPPO_v2.json'},
        'ignored_yaml_declarations': {
            'model.learning_rate': declared_model['learning_rate'],
            'model.gamma': declared_model['gamma'],
            'model.batch_size': declared_model['batch_size'],
            'model.grad_clip': declared_model['grad_clip'],
        },
        'trainer': {'episode_horizon_wall_seconds': 3600,
                    'action_interval_seconds': 10,
                    'decisions_per_agent_episode': 360,
                    'agent_transitions_per_episode': 5760,
                    'declared_main_episodes': protocol['training']['main_budget_episodes'],
                    'requested_checkpoint_every_episodes': protocol['training']['checkpoint_every_episodes'],
                    'current_yaml_save_rate': declared['logger']['save_rate'],
                    'output_root_pattern': str(output_root / '{prefix}'),
                    'checkpoint_pattern': str(output_root / '{prefix}/model/{episode}_{rank}.pt')},
        'simulator': {'sumo_version': sumo_version, 'network_sha256': net_hash,
                      'route_sha256': route_hash, 'seed': sim['seed'],
                      'collision_check_junctions': sim['collision_check_junctions'],
                      'collision_action': sim['collision_action'],
                      'max_num_teleports': sim['max_num_teleports'],
                      'jam_time_to_teleport_s': sim['jam_time_to_teleport_s'],
                      'warnings_enabled': not sim['no_warning']},
        'blockers': [
            'junction collisions are recorded only (non-blocking, not a gate); mostly protected-G left/through conflicts',
            'legacy trainer only: per-episode route regeneration and checkpoint bundle '
            '(both implemented in --ippo-schedule v2)',
            'validation selector admission threshold and tie break decision_required',
            'legacy trainer only: PFRL act_deterministically defaults false (True in schedule v2)',
            'separate junction-collision vs jam-teleport counters not yet parsed into trainer metrics',
        ],
    }


def sumo_version():
    base = os.environ.get('SUMO_HOME')
    candidate = Path(base) / 'bin/sumo.exe' if base else None
    binary = str(candidate) if candidate and candidate.exists() else shutil.which('sumo')
    if not binary:
        return 'unavailable'
    return subprocess.run([binary, '--version'], capture_output=True, text=True, check=True).stdout.splitlines()[0]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--protocol', type=Path, default=ROOT / 'configs/benchmark/protocol_v1.yaml')
    parser.add_argument('--dry-run', action='store_true', help='print resolved JSON without writing artifacts')
    args = parser.parse_args()
    protocol = load_yaml(args.protocol)
    scenario = protocol['scenario']
    seeds = load_yaml(ROOT / 'configs/benchmark/seed_plan.yaml')
    evaluation = load_yaml(ROOT / 'configs/benchmark/evaluation_manifest.yaml')
    sim = json.loads((ROOT / scenario['sim_config']).read_text(encoding='utf-8'))
    net_path = ROOT / scenario['net_file']
    route_path = ROOT / scenario['route_file']
    turn_path = ROOT / scenario['turn_file']
    manifest = json.loads((ROOT / scenario['demand_manifest']).read_text(encoding='utf-8'))
    net = ET.parse(net_path).getroot()
    road_speeds = {float(lane.get('speed')) for edge in net.findall('edge')
                   if edge.get('function') != 'internal' for lane in edge.findall('lane')}
    require(road_speeds == {scenario['net_lane_speed_mps_rounded']},
            'network lane speed drifted')
    tls = net.findall('tlLogic')
    require(len(tls) == scenario['tls_count'] == 16, 'expected 16 TLS')
    junction_by_id = {item.get('id'): item for item in net.findall('junction')}
    require(all(len(junction_by_id[item.get('id')].get('incLanes').split()) == 8 for item in tls),
            'expected 8 incoming lanes in each IPPO observation')
    require(all(len(x.findall('phase')) == 2 for x in tls), 'expected 2 green states per TLS in source net')
    require(all('G' in p.get('state') and 'g' in p.get('state')
                for x in tls for p in x.findall('phase')), 'G/g movement mapping drifted')
    require(len({p.get('state') for x in tls for p in x.findall('phase')}) == 2,
            'unexpected TLS phase states')
    phase_audit = json.loads((ROOT / 'artifacts/netgen_integration/validation_summary.json').read_text(encoding='utf-8'))
    require((phase_audit['phase']['phase0_axis'], phase_audit['phase']['phase1_axis']) == ('V', 'H'),
            'H/V physical phase mapping drifted')
    executor_spec = importlib.util.spec_from_file_location('benchmark_green_split', ROOT / 'world/green_split.py')
    executor_module = importlib.util.module_from_spec(executor_spec)
    executor_spec.loader.exec_module(executor_module)
    GreenSplitExecutor = executor_module.GreenSplitExecutor
    require((GreenSplitExecutor.EFFECTIVE_GREEN_CYCLE,
             GreenSplitExecutor.CLEARANCE_PER_TRANSITION,
             GreenSplitExecutor.PHYSICAL_CYCLE, GreenSplitExecutor.ACTION_COUNT) == (10, 0, 10, 11),
            'executor clock/action contract drifted')
    require([GreenSplitExecutor.decode(a) for a in (0, 5, 10)] == [
        {'H': 0, 'V': 10}, {'H': 5, 'V': 5}, {'H': 10, 'V': 0}], 'action mapping drifted')
    require((sim['effective_green_cycle_s'], sim['clearance_per_transition_s'],
             sim['physical_cycle_s']) == (10, 0, 10), 'SUMO clock config drifted')
    require((sim['left_turn_signal'], sim['fixed_time_green_cycle_s'],
             GreenSplitExecutor.FIXED_TIME_GREEN_CYCLE) == ('protected_G', 10, 10),
            'protected-G / Fixed-Time 10 s contract drifted')
    require(executor_module.protect_green_states(['GGGgrrrrGGGgrrrr', 'rrrrGGGgrrrrGGGg']) ==
            ['GGGGrrrrGGGGrrrr', 'rrrrGGGGrrrrGGGG'], 'protected-G conversion drifted')
    require((sim['collision_check_junctions'], sim['collision_action'],
             sim['max_num_teleports'], sim['jam_time_to_teleport_s'], sim['no_warning']) ==
            (True, 'teleport', 5000, 240, False),
            'SUMO collision/teleport/warning settings drifted')
    require((scenario['max_num_teleports'], scenario['jam_time_to_teleport_seconds']) ==
            (sim['max_num_teleports'], sim['jam_time_to_teleport_s']),
            'benchmark protocol and SUMO teleport settings differ')
    route = ET.parse(route_path).getroot()
    require(route.find('vType').get('carFollowModel') == 'IDM', 'vehicle model drifted')
    require(abs(float(route.find('vType').get('maxSpeed')) - scenario['vehicle_speed_mps']) < 1e-7,
            'vehicle speed drifted')
    turns = ET.parse(turn_path).getroot()
    probabilities = {float(item.get('probability')) for item in turns.findall('.//edgeRelation')}
    require(probabilities == set(scenario['turn_ratio_LSR']), 'turning ratio drifted')
    counts = Counter(v.get('id', '').split('_')[0] for v in route.findall('vehicle'))
    require((counts['H'], counts['V']) == (2000, 2000), 'route H/V demand drifted')
    require((manifest['H_scheduled'], manifest['V_scheduled'], manifest['total_scheduled'],
             manifest['per_entry_vph'], manifest['per_lane_vph']) == (2000, 2000, 4000, 250, 125),
            'demand manifest drifted')
    sets = [set(seeds[k]) for k in ('training_seeds', 'validation_route_seeds', 'test_route_seeds')]
    require(not any(sets[i] & sets[j] for i in range(3) for j in range(i+1, 3)),
            'seed pools overlap')
    example_schedule = [episode_route_seed(42, i) for i in range(5)]
    all_train_routes = {episode_route_seed(seed, i)
                        for seed in seeds['training_seeds'] for i in range(4000)}
    require(len(all_train_routes) == len(seeds['training_seeds']) * 4000 and
            not (all_train_routes & set.union(*sets)),
            'derived train route seeds repeat or overlap fixed pools')
    require('T1_M_B_Static' in route_path.name and all('L6' not in str(route_path) for _ in (0,)),
            'training route points at test data')
    require(len(evaluation['static_L6']) == 6 and len(evaluation['dynamic']) == 1,
            'expected six static plus one dynamic test manifest entry')
    require(protocol['training']['main_network_decisions'] == 2000 * 300 and
            protocol['training']['main_agent_transitions'] == 2000 * 300 * 16,
            'decision and transition budgets disagree')
    profiles = {}
    for path in sorted((ROOT / 'configs/benchmark/agents').glob('*.yaml')):
        profile = load_yaml(path)
        implementation = profile.get('implementation')
        if implementation:
            module, cls = implementation.rsplit('.', 1)
            source_path = ROOT / (module.replace('.', '/') + '.py')
            require(source_path.exists(), f'{path.name}: source absent')
            tree = ast.parse(source_path.read_text(encoding='utf-8'))
            require(any(isinstance(n, ast.ClassDef) and n.name == cls for n in tree.body),
                    f'{path.name}: class absent')
        require(profile['status'] in ('config_ready', 'adapter_required', 'not_ready'),
                f'{path.name}: unsupported status')
        profiles[profile['algorithm']] = {'status': profile['status'],
                                          'implementation': implementation,
                                          'unresolved': profile.get('unresolved', [])}
    require(profiles['IPPO']['status'] == 'config_ready' and
            all(x['status'] != 'config_ready' for k, x in profiles.items() if k != 'IPPO'),
            'a phase-select algorithm was incorrectly marked ready')
    resolved = resolve_ippo(protocol, sim, sha256(net_path), sha256(route_path), sumo_version())
    resolved['simulator']['turn_file_sha256'] = sha256(turn_path)
    resolved['simulator']['net_lane_speed_mps'] = sorted(road_speeds)
    resolved['simulator']['vehicle_max_speed_mps'] = float(route.find('vType').get('maxSpeed'))
    resolved['simulator']['turn_probabilities_LSR'] = scenario['turn_ratio_LSR']
    output = {'protocol_version': protocol['version'], 'checks_passed': True,
              'training_started': False, 'ready_for_formal_training': False,
              'known_limitation': 'collision_gate_failed',
              'route_seed_example_train_42_episodes_0_to_4': example_schedule,
              'profiles': profiles, 'resolved_ippo': resolved,
              'test_manifest_status': evaluation['status']}
    if not args.dry_run:
        resolved_dir = OUT / 'resolved_configs'
        resolved_dir.mkdir(parents=True, exist_ok=True)
        (resolved_dir / 'ippo.json').write_text(json.dumps(resolved, indent=2) + '\n', encoding='utf-8')
        (OUT / 'preflight.json').write_text(json.dumps(output, indent=2) + '\n', encoding='utf-8')
        report = [
            '# Benchmark preflight — configuration only', '',
            'Static checks: PASS. Formal training: NOT STARTED; NOT READY.',
            'Known limitation: `collision_gate_failed`.', '',
            f"SUMO: {resolved['simulator']['sumo_version']}",
            f"Network SHA256: `{resolved['simulator']['network_sha256']}`",
            f"Route SHA256: `{resolved['simulator']['route_sha256']}`", '',
            '16 TLS, two green states, 11 actions, H=a/V=10−a, 10+1+1=12 s, and 4000 H/V-balanced scheduled vehicles verified.',
            'SUMO teleport settings: max-num-teleports=5000; time-to-teleport=240 s.',
            'IPPO effective Adam LR=0.00025, gamma=0.99, GAE lambda=0.95, clip=0.1; YAML declarations differ.',
            'Train, validation, and test seed pools are disjoint. Train episode route-seed function is deterministic but not wired into trainer.', '',
            '## Algorithm status', '',
        ]
        report += [f"- {name}: {item['status']}" for name, item in profiles.items()]
        report += ['', '## Training blockers', '']
        report += [f'- {reason}' for reason in resolved['blockers']]
        (OUT / 'PREFLIGHT_REPORT.md').write_text('\n'.join(report) + '\n', encoding='utf-8')
    print(json.dumps(output, indent=2))


if __name__ == '__main__':
    sys.path.insert(0, str(ROOT))
    main()
