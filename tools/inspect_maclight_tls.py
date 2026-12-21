"""Offline TLS audit. No simulator imports and no changes to source XML.

Run from any directory: python tools/inspect_maclight_tls.py
Axis is the approach (incoming tangent), including turning movements.
SUMO request indices are resolved through junction intLanes and connection via,
never assumed to equal TLS linkIndex. Bit strings are read right to left.
This is a conservative protected-green conflict screen, NOT safety certification.
"""
import argparse
import csv
import hashlib
import itertools
import json
import math
from pathlib import Path
import xml.etree.ElementTree as ET

ROOT = Path(__file__).resolve().parents[1]


def tangent(lane, incoming):
    points = [tuple(map(float, p.split(','))) for p in lane.get('shape', '').split()]
    pairs = list(zip(points, points[1:]))
    for a, b in (reversed(pairs) if incoming else pairs):
        dx, dy = b[0] - a[0], b[1] - a[1]
        if math.hypot(dx, dy) > 1e-8:
            return dx, dy
    raise ValueError('Missing/non-directional lane shape: ' + lane.get('id'))


def axis(vector):
    dx, dy = map(abs, vector)
    # Conservative 22.5-degree tolerance around the cardinal axes.
    if dy <= dx * math.tan(math.pi / 8):
        return 'H'
    if dx <= dy * math.tan(math.pi / 8):
        return 'V'
    return 'other'


def write_csv(path, rows):
    if not rows:
        path.write_text('', encoding='utf-8')
        return
    with path.open('w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def audit(net, output):
    root = ET.parse(net).getroot()
    edges = {e.get('id'): e for e in root.findall('edge')}
    lanes = {(eid, l.get('index')): l for eid, e in edges.items() for l in e.findall('lane')}
    junctions = {j.get('id'): j for j in root.findall('junction')}
    movement_rows, phase_rows, conflict_rows = [], [], []
    groups, summaries, issues = {}, {}, []
    for tls in root.findall('tlLogic'):
        tid = tls.get('id')
        if tid in groups:
            raise ValueError('Multiple programs require explicit selection: ' + tid)
        groups[tid] = {'H': [], 'V': [], 'other': []}
        movements = []
        for c in root.findall('connection'):
            if c.get('tl') != tid:
                continue
            src, dst = lanes[c.get('from'), c.get('fromLane')], lanes[c.get('to'), c.get('toLane')]
            vin, vout = tangent(src, True), tangent(dst, False)
            ax = axis(vin)
            jid = edges[c.get('from')].get('to')
            j = junctions[jid]
            internal = j.get('intLanes', '').split()
            via = c.get('via')
            request_index = internal.index(via) if via in internal else None
            requests = {int(q.get('index')): q.attrib for q in j.findall('request')}
            if request_index is None or request_index not in requests:
                issues.append(f'{tid} link {c.get("linkIndex")}: unresolved conflict request')
            if ax == 'other':
                issues.append(f'{tid} link {c.get("linkIndex")}: non-cardinal approach')
            m = dict(tls_id=tid, signal_index=int(c.get('linkIndex')), from_lane=src.get('id'),
                     to_lane=dst.get('id'), via=via, direction=c.get('dir'), axis=ax,
                     outgoing_axis=axis(vout), incoming_dx=vin[0], incoming_dy=vin[1],
                     outgoing_dx=vout[0], outgoing_dy=vout[1], junction=jid, request_index=request_index)
            movement_rows.append(m)
            movements.append((m, requests.get(request_index)))
            groups[tid][ax].append(m)
        movements.sort(key=lambda v: v[0]['signal_index'])
        def conflict(a, b):
            ma, ra = a
            mb, rb = b
            if ma['junction'] != mb['junction'] or ra is None or rb is None:
                return None
            ia, ib = ma['request_index'], mb['request_index']
            if len(ra['foes']) <= ib or len(rb['foes']) <= ia:
                raise ValueError('Invalid conflict bitset')
            return ra['foes'][::-1][ib] == '1' or rb['foes'][::-1][ia] == '1'
        for ax in ('H', 'V'):
            selected = [m for m in movements if m[0]['axis'] == ax]
            for a, b in itertools.combinations(selected, 2):
                if conflict(a, b):
                    ma, mb = a[0], b[0]
                    conflict_rows.append(dict(tls_id=tid, axis=ax, signal_a=ma['signal_index'],
                        signal_b=mb['signal_index'], movement_a=f"{ma['from_lane']} -> {ma['to_lane']} ({ma['direction']})",
                        movement_b=f"{mb['from_lane']} -> {mb['to_lane']} ({mb['direction']})"))
        for i, p in enumerate(tls.findall('phase')):
            state = p.get('state')
            if {m[0]['signal_index'] for m in movements} != set(range(len(state))):
                raise ValueError(f'{tid}: signal coverage/state length mismatch')
            active = [m[0] for m in movements if state[m[0]['signal_index']] in 'Ggs']
            protected = [m for m in movements if state[m[0]['signal_index']] == 'G']
            active_axes = {m['axis'] for m in active}
            protected_axes = {m[0]['axis'] for m in protected}
            yellow = any(s in 'yY' for s in state)
            kind = 'mixed' if yellow and active else 'yellow' if yellow else 'green' if active else 'red'
            main = 'TRANSITION' if yellow or not active else next(iter(protected_axes)) if len(protected_axes) == 1 else 'MIXED'
            bad = [(a[0]['signal_index'], b[0]['signal_index']) for a,b in itertools.combinations(protected,2) if conflict(a,b)]
            phase_rows.append(dict(tls_id=tid, program=tls.get('programID'), phase_index=i,
                duration=p.get('duration'), state=state, kind=kind, main_axis=main,
                all_active_axes=','.join(sorted(active_axes)), protected_conflicts=json.dumps(bad),
                controlled_movements='; '.join(f"{m[0]['signal_index']}:{m[0]['from_lane']}->{m[0]['to_lane']} via {m[0]['via']} ({m[0]['direction']},{m[0]['axis']},{state[m[0]['signal_index']]})" for m in movements)))
        summaries[tid] = dict(phases=len(tls.findall('phase')), movements=len(movements),
                              incoming_edges=len({m[0]['from_lane'].rsplit('_',1)[0] for m in movements}))
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output/'tls_movements.csv', movement_rows)
    write_csv(output/'tls_inspection.csv', phase_rows)
    write_csv(output/'tls_axis_conflicts.csv', conflict_rows)
    (output/'movement_groups.json').write_text(json.dumps(groups, indent=2), encoding='utf-8')
    result = dict(source=str(net), sha256=hashlib.sha256(net.read_bytes()).hexdigest(),
                  tls=summaries, phase_count=len(phase_rows), movement_count=len(movement_rows),
                  axis_conflict_pairs=len(conflict_rows), unresolved=issues,
                  strict_all_protected_two_phase_screen_passed=not conflict_rows and not issues,
                  candidate_generated=False)
    (output/'tls_summary.json').write_text(json.dumps(result, indent=2), encoding='utf-8')
    lines = ['# TLS inspection', '', 'Approach axis comes from incoming lane geometry; turns retain their incoming axis.',
        'Main axis uses protected G; all_active_axes includes permissive g and stop/yield s.',
        'Any yellow excludes a phase from logical actions, even when other signals remain green.', '',
        '| TLS | Phase | Seconds | State | Kind | Main axis | All active axes |',
        '|---|---:|---:|---|---|---|---|']
    for p in phase_rows:
        lines.append(f"| {p['tls_id']} | {p['phase_index']} | {p['duration']} | `{p['state']}` | {p['kind']} | {p['main_axis']} | {p['all_active_axes']} |")
    lines += ['', '## Movement map', '', '| TLS | Signal | Incoming lane | Outgoing lane | Via | Turn | Approach axis | Request |', '|---|---:|---|---|---|---|---|---:|']
    for m in movement_rows:
        lines.append(f"| {m['tls_id']} | {m['signal_index']} | {m['from_lane']} | {m['to_lane']} | {m['via']} | {m['direction']} | {m['axis']} | {m['request_index']} |")
    lines += ['', '## Conflicts if every movement in an axis is protected green', '', '| TLS | Axis | Signal pair | Movement A | Movement B |', '|---|---|---|---|---|']
    for c in conflict_rows:
        lines.append(f"| {c['tls_id']} | {c['axis']} | {c['signal_a']}, {c['signal_b']} | {c['movement_a']} | {c['movement_b']} |")
    lines += ['', '## Unresolved mappings', '', *(issues or ['None.']), '', 'Foes are a conservative conflict screen, not proof that permissive turns are unsafe. No candidate is generated by this audit.']
    (output/'tls_inspection.md').write_text('\n'.join(lines)+'\n', encoding='utf-8')
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--net', type=Path, default=ROOT/'data/tsc2bin/base_network/ff_original.net.xml')
    parser.add_argument('--output', type=Path, default=ROOT/'artifacts')
    args = parser.parse_args()
    print(json.dumps(audit(args.net, args.output), indent=2))
