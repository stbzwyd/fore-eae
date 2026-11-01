"""CPU-only fixture: objective identities, verified transport and dev registration."""
from pathlib import Path
import ast
import hashlib
import importlib.util
import io
import json
import sys
import time

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
spec=importlib.util.spec_from_file_location('objective_handoff_test',HERE/'handoff.py')
m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)


def main():
    ast.parse((HERE/'handoff.py').read_text())
    checks={}
    checks['three_expected_obj14_keys']=set(m.EVENTS)=={'obj14_full_4000','obj14_full_9000','obj14_control_9000'}
    checks['new_outbox_only']=all('craft_20261101_objective_fix/runtime/eval_requests' in str(m.event_path(k)) for k in m.EVENTS)
    first='obj14_full_4000';row=m.EVENTS[first]
    event=dict(status='READY_FOR_H20_DEV',objective_revision=m.REVISION,checkpoint=str(m.checkpoint_path(first)),experiment=row['experiment'],stage=row['stage'],steps=row['step'])
    m.validate_event(first,event)
    try:m.validate_event(first,dict(event,checkpoint=str(ROOT/'checkpoints/pi05_aloha_full_base/craft_20261031_full_s42/4000')))
    except ValueError:checks['old_experiment_rejected']=True
    else:checks['old_experiment_rejected']=False
    fixture=HERE/'validation'/str(time.time_ns())
    m.ROOT=fixture;m.HERE=fixture/'transfers/craft_objective_20261101';m.HERE.mkdir(parents=True)
    m.wire_transport()
    directory=fixture/'eval/craft_h20_20261101';directory.mkdir(parents=True)
    frozen=json.loads((ROOT/'validation/research_20261101/live_status/H20_SNAPSHOT.json').read_text())
    registry=frozen['files']['eval/craft_h20_20261101/REGISTRY.json']
    assert len(registry['jobs'])==3 and registry['received']==[]
    (directory/'REGISTRY.json').write_text(json.dumps(registry))
    (directory/'TEMPLATES.json').write_bytes((ROOT/'eval/craft_h20_20261101/TEMPLATES.json').read_bytes())
    baseline=json.dumps(registry['jobs'],sort_keys=True)
    blobs={'params/weights.bin':b'fixture executable action weights',
           '_CHECKPOINT_METADATA':b'fixture committed metadata',
           'assets/norm_stats.json':b'{}'}
    files=[]
    for name,data in blobs.items():
        digest=hashlib.sha256(data).hexdigest()
        files.append(dict(path=name,size=len(data),sha256=digest,chunks=[dict(offset=0,size=len(data),sha256=digest)]))
    manifest=dict(key=first,destination=str(m.checkpoint_path(first).relative_to(fixture)),files=files,total_bytes=sum(len(v) for v in blobs.values()))
    m.transport.receive(dict(action='init',key=first,manifest=manifest))
    stdin=sys.stdin
    class Stream:
        def __init__(self,data):self.buffer=io.BytesIO(data)
    try:
        sys.stdin=Stream(b'gateway dial addr failed fixture')
        try:m.transport.receive(dict(action='put',key=first,path='params/weights.bin',chunk=0))
        except ValueError:checks['bad_bytes_rejected']=True
        else:checks['bad_bytes_rejected']=False
        checks['bad_bytes_preserved']=len(list((m.HERE/'staging'/first/'quarantine').iterdir()))==1
        for name,data in blobs.items():
            sys.stdin=Stream(data)
            m.transport.receive(dict(action='put',key=first,path=name,chunk=0))
            assert m.transport.receive(dict(action='status',key=first,path=name,chunk=0))['verified']
    finally:sys.stdin=stdin
    result=m.transport.receive(dict(action='promote',key=first))
    checks['sha_promotion_registered_six_jobs']=result['jobs']==6
    checks['promotion_idempotent']=m.transport.receive(dict(action='promote',key=first))['jobs']==6
    for key in list(m.EVENTS)[1:]:m.register(key,m.checkpoint_path(key),m.HERE/'staging'/key/'VERIFIED.json')
    actual=json.loads((directory/'REGISTRY.json').read_text())
    base=[j for j in actual['jobs'] if j['model_group']=='fm42']
    methods=[j for j in actual['jobs'] if j['model_group']!='fm42']
    checks['baseline_exactly_unchanged']=json.dumps(base,sort_keys=True)==baseline
    checks['three_checkpoints_nine_dev_jobs']=len(methods)==9 and len({j['name'] for j in actual['jobs']})==12
    checks['all_mappings_exact']=all(j['checkpoint']==str(m.checkpoint_path(j['model_group'])) for j in methods)
    checks['dev_only_same_frozen_batch']=all(j['batch_id']=='h20_craft_dev_20261101' and j['panel']==('dev_odd' if j['kind']=='e0' else 'screen2') and j['episodes']==(list(range(1,20,2)) if j['kind']=='e0' else list(range(20,40))) for j in methods)
    checks['sealed_only_after_all_three']=actual['sealed'] and set(actual['received'])==m.EXPECTED
    checks['existing_receiver_key_rejected']=False
    try:m.register('full_4000',m.checkpoint_path(first),m.HERE/'x')
    except ValueError:checks['existing_receiver_key_rejected']=True
    proof=dict(status='PASS' if all(checks.values()) else 'FAIL',checks=checks,fixture=str(fixture),
        source_sha256={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in [HERE/'handoff.py',HERE/'check_cpu.py',ROOT/'transfers/craft_20261101/handoff.py']},
        transport_chunk_size=m.transport.CHUNK,existing_authenticated_channel_only=True,
        note='CPU fixture only; does not mean real checkpoint transferred or evaluation started.')
    (HERE/'CPU_ACCEPTANCE.json').write_text(json.dumps(proof,indent=2)+'\n')
    print(json.dumps(proof))
    assert proof['status']=='PASS'


if __name__=='__main__':main()
