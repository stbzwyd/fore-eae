"""CPU contract check: no early admission and nine matched, additive jobs."""
import copy
import hashlib
import importlib.util
import json
from pathlib import Path
import tempfile

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
spec = importlib.util.spec_from_file_location('registration_check', HERE/'register_eval.py')
m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
templates = json.loads((ROOT/'eval/craft_h20_20261101/TEMPLATES.json').read_text())
with tempfile.TemporaryDirectory(prefix='eval_cpu_', dir=HERE) as folder:
    fixture = Path(folder); m.ROOT=fixture/'logical'; m.SHARED=fixture/'shared'
    m.TRAIN=fixture/'train'; m.WORK=fixture/'registration'; m.EVAL=fixture/'eval'
    m.EVAL.mkdir(); m.WORK.mkdir(); m.atomic(m.EVAL/'TEMPLATES.json', templates)
    old=[]
    for group, exp in [('fm42', 'motiona100_20261027_v2_push_s42'), ('obj14_control_4000',m.EXP42)]:
        for kind, rep in [('e0',0),('e0',1),('e1',0)]:
            j=copy.deepcopy(templates[kind]);j.update(name=f'old_{group}_{kind}{rep}',model_group=group,
                checkpoint=str(fixture/'checkpoints'/exp/('5000' if group=='fm42' else '4000')),
                service='plain' if group=='fm42' else 'craft')
            old.append(j)
    registry=dict(batch_id='h20_craft_dev_20261101',jobs=old,received=['obj14_control_4000'],sealed=False)
    m.atomic(m.EVAL/'REGISTRY.json',registry)
    assert m.completion() is None
    cp=m.SHARED/'checkpoints/pi05_aloha_full_base'/m.EXP43/'4000'
    m.atomic(cp/'_CHECKPOINT_METADATA',{});m.atomic(cp/'params/_METADATA',{})
    m.atomic(m.TRAIN/'eval_requests/control4000.json',dict(status='READY_FOR_H20_DEV',checkpoint=str(cp)))
    m.atomic(m.TRAIN/'jobs/control/TERMINAL.json',dict(status='FAILED',exit_code=1,durable_step=4000))
    assert m.completion() is None
    m.atomic(m.TRAIN/'jobs/control/TERMINAL.json',dict(status='COMPLETE',exit_code=0,durable_step=4000))
    assert m.completion()[0] == cp
    routed=[];m.shared_routes=lambda jobs:routed.extend(jobs)
    jobs=m.register(cp);after=m.read(m.EVAL/'REGISTRY.json')
    assert after['jobs'][:len(old)]==old and len(after['jobs'])==len(old)+9
    assert {k:after[k] for k in registry if k!='jobs'}=={k:registry[k] for k in registry if k!='jobs'}
    assert len([j for j in after['jobs'] if j['model_group']=='fm42'])==3
    assert len({j['name'] for j in jobs})==9 and len(routed)==9
    for j in jobs:
        t=templates[j['kind']]
        assert j['batch_id']==m.BATCH and j['tasks']==t['tasks'] and j['test_locked']
        assert j['episodes']==(list(range(1,20,2)) if j['kind']=='e0' else list(range(20,40)))
        assert (j['expert_panel']==t['expert_panel']) if j['kind']=='e0' else (j['scene_panel']==t['scene_panel'])
        assert j['out'].endswith(j['name']) and str(m.SHARED) in j['physical_out']
    for group in m.GROUPS:
        assert [(j['kind'],j['replicate']) for j in jobs if j['model_group']==group]==[('e0',0),('e0',1),('e1',0)]
    assert [j['service'] for j in jobs[:3]]==['plain','craft','craft']
    m.register(cp);assert m.read(m.EVAL/'REGISTRY.json')==after
proof=dict(status='PASS',checks=['request alone or failed terminal never admits','native COMPLETE4000 admits',
    'nine matched fresh jobs; frozen dev/noise/screen2 templates','old jobs and original fm42 triple unchanged',
    'idempotent append; unique groups and shared output destinations'],
    source_sha256={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in [HERE/'register_eval.py',Path(__file__)]},gpu_started=False)
(HERE/'EVAL_REGISTRATION_CPU.json').write_text(json.dumps(proof,indent=2)+'\n')
print(json.dumps(proof))
