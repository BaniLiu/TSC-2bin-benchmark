"""Dependency smoke only: original phases/routes, no training or candidate safety claim."""
import json
import os
from pathlib import Path
import sys
from types import SimpleNamespace
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import sumo
os.environ.setdefault('SUMO_HOME', sumo.SUMO_HOME)
import libsumo
import traci
import sumolib
import environment
from world.world_sumo import World
from common.registry import Registry

out = ROOT / 'artifacts'
net = ROOT / 'data/tsc2bin/base_network/ff_original.net.xml'
routes = Path('C:/Code/MacLight-main/env/map/ff_normal.rou.xml')
results = {}
for name, engine in [('traci', traci), ('libsumo', libsumo)]:
    started = False
    try:
        engine.start([sumolib.checkBinary('sumo'), '-n', str(net), '-r', str(routes), '--seed','0','--no-step-log','true'])
        started = True
        ids = list(engine.trafficlight.getIDList())
        assert len(ids) == 16
        departed = 0
        for _ in range(60):
            engine.simulationStep()
            departed += engine.simulation.getDepartedNumber()
        assert engine.simulation.getTime() == 60 and departed > 0
        results[name] = {'seconds':60, 'tls':len(ids), 'departed':departed, 'version':engine.getVersion(), 'status':'PASS'}
    finally:
        if started:
            engine.close()
    (out/'dependency_smoke.json').write_text(json.dumps(results,indent=2),encoding='utf8')

Registry.mapping['logger_mapping']['path'] = SimpleNamespace(path=str(out))
for backend in ('traci', 'libsumo'):
    config = dict(dir=str(ROOT), roadnetFile=str(net), flowFile=str(routes), gui=False,
                  no_warning=False, name='dependency_smoke_'+backend, interval=1.0)
    path = out / ('dependency_smoke_'+backend+'.json')
    path.write_text(json.dumps(config,indent=2),encoding='utf8')
    w = None
    try:
        w = World(str(path), interface=backend)
        assert len(w.intersections)==16
        assert all(len(i.phases)==8 for i in w.intersections)
        w.reset()
        for _ in range(60):
            w.step([0]*16)
        assert w.get_current_time()==60
        results['world_'+backend]={'status':'PASS','tls':16,'green_actions_each':8,'seconds_after_reset':60,
                                  'note':'Original green hold only; constructor also samples 500 steps. No transition safety claim.'}
    finally:
        if w is not None:
            w.eng.close()
    (out/'dependency_smoke.json').write_text(json.dumps(results,indent=2),encoding='utf8')
print(json.dumps(results,indent=2))
