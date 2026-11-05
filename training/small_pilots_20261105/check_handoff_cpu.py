"""Real tiny-file transfer/registration and routing checks; no GPU or network."""
import copy
import importlib.util
import io
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
from unittest.mock import patch
import sys

import handoff as h

ROOT = h.ROOT
def load(name, path):
    spec=importlib.util.spec_from_file_location(name,path)
    value=importlib.util.module_from_spec(spec);spec.loader.exec_module(value);return value
launcher=load('pilot_route_test',ROOT/'eval/craft_h20_20261101/launch_h204_r2.py')
controller=load('pilot_retry_test',ROOT/'eval/craft_h20_20261101/controller_r2.py')
checks=[]
h.WORK.mkdir(parents=True,exist_ok=True)
with tempfile.TemporaryDirectory(prefix='cpu_',dir=h.WORK) as tmp:
    tmp=Path(tmp);source=tmp/'source';shared=tmp/'physical_shared';work=tmp/'source_work';remote=shared/'transfer';reg=tmp/'registry'
    reg.mkdir(parents=True)
    base=[]
    for group,experiment,step,service in [('fm42','motiona100_20261027_v2_push_s42','5000','plain'),
                                         ('obj14_control_4000','craft_20261101_obj14_fmonly_s42','4000','craft')]:
        base.append(dict(name='old_'+group,model_group=group,checkpoint=str(tmp/experiment/step),
            checkpoint_layout='native',checkpoint_receipt=str(tmp/(group+'.json')),
            checkpoint_evidence=[],service=service))
    original=dict(machine='h20-4',batch_id='original_batch',jobs=base,received=['old'],sealed=True)
    h.atomic(reg/'REGISTRY.json',original)
    templates={kind:dict(kind=kind,tasks=['t1','t2'],episodes=[0],expert_panel={'kept':True}) for kind in ('e0','e1')}
    h.atomic(reg/'TEMPLATES.json',templates)
    with patch.object(h,'ROOT',source),patch.object(h,'WORK',work),patch.object(h,'SHARED',shared),\
         patch.object(h,'REMOTE_WORK',remote),patch.object(h,'REGISTRY_DIR',reg),patch.object(h,'EVENTS',tmp/'events'):
        with patch.object(h.transport,'transfer',side_effect=AssertionError('Transfer before ready')):
            assert h.one_pass()['arms']==dict(m2='WAIT_CHECKPOINT',weighted='WAIT_CHECKPOINT')
        checks.append('No checkpoint event means no transfer or registration')
        for arm in h.ARMS:
            cp=h.checkpoint(arm);(cp/'params').mkdir(parents=True)
            (cp/'_CHECKPOINT_METADATA').write_text('{}')
            (cp/'params/_METADATA').write_text('{}')
            (cp/'params/tiny').write_bytes((arm*17).encode())
            event=dict(status='EVAL_READY',arm=arm,checkpoint=str(cp),experiment=f'small_20261105_{arm}_main_s42',
                       stage_steps=4000,total_steps=5000,training_seed=42)
            h.validate_event(arm,event)
            try:h.validate_event(arm,dict(event,total_steps=4000))
            except ValueError:pass
            else:raise AssertionError('Unmatched budget accepted')
            h.configure();manifest=h.transport.source_manifest(arm,cp)
            h.configure(receiver=True)
            with patch.object(h.transport.shutil,'disk_usage',return_value=SimpleNamespace(free=10**15)):
                h.transport.receive(dict(action='init',key=arm,manifest=manifest))
                for row in manifest['files']:
                    for i,chunk in enumerate(row['chunks']):
                        request=dict(action='put',key=arm,path=row['path'],chunk=i)
                        raw=(cp/row['path']).read_bytes()[chunk['offset']:chunk['offset']+chunk['size']]
                        if row['path']=='params/tiny':
                            with patch.object(sys,'stdin',SimpleNamespace(buffer=io.BytesIO(b'gateway error'))):
                                try:h.transport.receive(request)
                                except ValueError:pass
                                else:raise AssertionError('Corrupt chunk accepted')
                        with patch.object(sys,'stdin',SimpleNamespace(buffer=io.BytesIO(raw))):
                            h.transport.receive(request)
                        assert h.transport.receive(dict(request,action='status'))['verified']
                result=h.transport.receive(dict(action='promote',key=arm))
                assert result['ok'] and Path(result['checkpoint']).is_relative_to(shared)
                h.transport.receive(dict(action='promote',key=arm))
        now=h.read(reg/'REGISTRY.json')
        assert now['jobs'][:2]==original['jobs'] and now['received']==original['received'] and now['sealed'] is True
        jobs=now['jobs'][2:];assert len(jobs)==12 and len({j['name'] for j in jobs})==12
        assert {j['model_group'] for j in jobs}=={'smallpilot_'+x for x in ('fm42','split42','m2','weighted')}
        for job in jobs:
            assert job['batch_id']==h.BATCH and job['machine']=='h20-4'
            assert Path(job['out']).is_relative_to(shared)
            assert controller.attempts_root(job).is_relative_to(shared)
            assert job['episodes']==(list(range(1,20,2)) if job['kind']=='e0' else list(range(20,40)))
        assert list(remote.glob('staging/*/quarantine/*'))
        checks+=['Both pilots transfer with per-chunk and final SHA verification',
                 'Corrupt gateway bytes rejected and retained',
                 'Idempotent registration gives 12 same-host same-batch jobs; baselines only once',
                 'Original registry bookkeeping and jobs unchanged; new weights/results physically shared']

source=ROOT/'eval';physical=Path('/data/yandong.wang/workspace/fore/h20_shared_20261104/eval/results')
job=dict(name='smallpilot_20261105_m2_e0_r0',small_pilot=True,out=str(physical/'smallpilot_20261105_m2_e0_r0'))
wrapped=SimpleNamespace(HERE=source)
launcher.route_small_pilot_outputs(job,wrapped)
assert wrapped.HERE/'results'/job['name']==Path(job['out'])
assert wrapped.HERE/'step_eval.py'==source/'step_eval.py' and wrapped.HERE.__fspath__()==str(source)
retry=controller.attempt_job(job,1)
assert Path(retry['out'])==physical/(job['name']+'_retry1')
old=dict(name='old',out=str(ROOT/'eval/results/old'))
assert controller.attempt_job(old,1)['out']==str(ROOT/'eval/results/old_retry1')
assert controller.attempt_job(old,0)==old
assert controller.attempts_root(old)==controller.WORK/'attempts'
assert launcher.SERVICE_ARGS=={'smallpilot_m2':['--arm','m2'],'smallpilot_weighted':['--arm','weighted']}
checks+=['Physical output routing retains frozen worker/cwd paths',
         'Retries stay in their original parent directory for old and new batches',
         'Pilot-specific server arms explicit, existing services unchanged']
receipt=dict(status='PASS',checks=checks,gpu_started=False,network_calls=False)
h.atomic(h.HERE/'HANDOFF_CPU_CHECK.json',receipt)
print(json.dumps(receipt,indent=2))
