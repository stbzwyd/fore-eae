"""Pure-file registration simulation; never transfers weights or runs policies."""
import hashlib,importlib.util,json,tempfile
from pathlib import Path
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[1]
spec=importlib.util.spec_from_file_location('aux03_handoff_cpu',HERE/'handoff.py');h=importlib.util.module_from_spec(spec);spec.loader.exec_module(h)
assert len(h.EVENTS)==5 and 'obj14_control_9000' not in h.EVENTS
fixture=HERE/'cpu_fixture';fixture.mkdir(exist_ok=True)
h.ROOT=fixture;h.HERE=fixture/'transfers/craft_tuning_20261103';h.wire_transport()
d=fixture/'eval/craft_h20_20261101';d.mkdir(parents=True,exist_ok=True)
base=[dict(name=f'fm_{k}_{r}',model_group='fm42',kind=k,replicate=r) for k,r in [('e0',0),('e0',1),('e1',0)]]
h.atomic(d/'REGISTRY.json',dict(batch_id='h20_craft_dev_20261101',machine='h20-4',jobs=base,received=[],sealed=False))
h.atomic(d/'TEMPLATES.json',dict(e0=dict(kind='e0'),e1=dict(kind='e1')))
h.atomic(d/'runtime/state.json',dict(jobs={}))
for key in h.EVENTS:
 row=h.EVENTS[key];cp=h.checkpoint_path(key)
 event=dict(status='READY_FOR_H20_DEV',objective_revision=h.REVISION,checkpoint=str(cp),stage=row['stage'],steps=row['step'],experiment=row['experiment'])
 h.validate_event(key,event);r=h.register(key,cp,fixture/f'{key}_proof.json')
 assert len([j for j in r['jobs'] if j.get('model_group')==key])==2
 r=h.register(key,cp,fixture/f'{key}_proof.json')
 assert len([j for j in r['jobs'] if j.get('model_group')==key])==2
assert not r['sealed'] and len(r['jobs'])==13
first=h.advance();assert len(first['waiting_e0'])==5 and not first['added_e1']
states={j['name']:dict(status='COMPLETE') for j in r['jobs'] if j['model_group']!='fm42'}
h.atomic(d/'runtime/state.json',dict(jobs=states));last=h.advance()
r=json.loads((d/'REGISTRY.json').read_text())
assert len(r['jobs'])==18 and r['sealed'] and len(last['added_e1'])==5
assert [j for j in r['jobs'] if j.get('model_group')=='fm42']==base
assert h.advance()['added_e1']==[]
sources=[HERE/'handoff.py',ROOT/'transfers/craft_20261101/handoff.py']
proof=dict(status='PASS',checks=['five exact checkpoint identities','control4000 instead of9000','two E0 jobs before E1','idempotent registration','existing FM jobs unchanged','E1 append after E0 completes','seal after all15 method jobs registered'],source_sha256={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in sources})
(HERE/'CPU_ACCEPTANCE.json').write_text(json.dumps(proof,indent=2)+'\n');print(json.dumps(proof))
