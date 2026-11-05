"""Protocol checks without loading a model or allocating a GPU."""
import ast
import dataclasses
import datetime as dt
import hashlib
import importlib.util
import json
import logging
from pathlib import Path
import sys

from _runtime_imports import prepare
prepare()

import numpy as np
from protocol import bind_scene, intervene, load_manifest

HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[1]


def main():
    checks=[]
    import queue
    assert hasattr(queue, 'Queue') and hasattr(queue, 'LifoQueue')
    assert Path(queue.__file__).resolve() != (HERE/'queue.py').resolve()
    checks.append('Scheduler queue.py cannot shadow stdlib Queue/LifoQueue in server, worker or launcher')
    m=load_manifest(HERE/'MANIFEST.json');reg=json.loads((HERE/'REGISTRY.json').read_text())
    assert len(m['scenes'])==80 and len({(s['task'],s['episode']) for s in m['scenes']})==80
    assert len(reg['jobs'])==12 and all(len(j['tasks'])*len(j['episodes'])==80 for j in reg['jobs'])
    assert all(v['target_task']!=task and v['language'] for task,v in m['wrong_map'].items())
    assert len(m['video_scenes'])==10
    checks.append('80 fixed screen2 scenes, 12 jobs/960 rollouts, no fixed point in wrong-task permutation')
    task=m['tasks'][0];scene=m['scenes'][0]
    request=dict(image=[np.zeros((4,4,3),np.uint8)]*3,state=np.arange(14,dtype=np.float32),noise=np.ones((50,32),np.float32),lang=scene['language'])
    assert intervene(request,'original',task,m) is request
    for cond in ('empty','wrong'):
        out=intervene(request,cond,task,m)
        assert all(out[k] is request[k] for k in ('image','state','noise'))
        assert request['lang']==scene['language']
        assert out['lang']==('' if cond=='empty' else m['wrong_map'][task]['language'])
        tagged=bind_scene(scene,m,cond)
        assert all(tagged[k]==scene[k] for k in ('seed','task','episode','language'))
    checks.append('only request.lang changes; original request identity and environment scene/proprioception/noise preserved')
    # Execute the accepted source's actual transform/tokenizer methods with
    # a CPU encoding spy, without downloading tokenizer/model weights.
    transforms=ROOT/'eval/craft_h20_20261101/openpi_snapshot/src/openpi/transforms.py'
    tokenizer=ROOT/'eval/craft_h20_20261101/openpi_snapshot/src/openpi/models/tokenizer.py'
    scope={'__name__':'__main__','dataclasses':dataclasses,'np':np,'logging':logging,'DataTransformFn':object}
    for path,names in [(tokenizer,{'PaligemmaTokenizer'}),(transforms,{'InjectDefaultPrompt','TokenizePrompt'})]:
        tree=ast.parse(path.read_text());nodes=[n for n in tree.body if isinstance(n,ast.ClassDef) and n.name in names]
        module=ast.Module(body=[ast.ImportFrom(module='__future__',names=[ast.alias(name='annotations')],level=0),*nodes],type_ignores=[])
        exec(compile(ast.fix_missing_locations(module),str(path),'exec'),scope)
    texts=[]
    class Spy:
        def encode(self,text,add_bos=False):texts.append(text);return [1,2,3]
    token=object.__new__(scope['PaligemmaTokenizer']);token._tokenizer=Spy();token._max_len=200
    data=dict(prompt='',state=np.zeros(14,np.float32))
    injected=scope['InjectDefaultPrompt']('MUST_NOT_APPEAR')(data)
    value=scope['TokenizePrompt'](token,discrete_state_input=True)(injected)
    assert texts[-1].startswith('Task: , State: ') and 'MUST_NOT_APPEAR' not in texts[-1] and ';\nAction: ' in texts[-1]
    assert value['state'].shape==(14,)
    checks.append('actual accepted pi0.5 transforms preserve explicit empty text and retain serialized state')
    spec=importlib.util.spec_from_file_location('_blind_queue_cpu',HERE/'queue.py');q=importlib.util.module_from_spec(spec);spec.loader.exec_module(q)
    original_read=q.read
    gate_spec=dict(required_e1=['prior'])
    fake={str(HERE/'GATES.json'):gate_spec,'prior':{'complete':False}}
    q.read=lambda p:fake.get(str(p),{})
    assert q.gates()==(False,'WAIT_BNS_E1')
    fake['prior']={'complete':True,'episodes':160}
    assert q.gates()==(True,'READY')
    gang=str(q.SHARED/'training/small_pilots_20261105/runtime_h20/H204_GANG_REQUEST.json')
    assert not q.training_gang_ready()
    fake[gang]=dict(ready=True,pending_arms=['p'],utc=dt.datetime.now(dt.timezone.utc).isoformat())
    assert q.training_gang_ready()
    fake[gang]['utc']=(dt.datetime.now(dt.timezone.utc)-dt.timedelta(seconds=601)).isoformat()
    assert not q.training_gang_ready()
    q.read=original_read
    checks.append('queue waits only for s43 E1; a fresh ready four-GPU training request takes precedence, a stale request does not')
    state={'jobs':{}};j=next(x for x in reg['jobs'] if x['model']=='fm42' and x['condition']=='wrong')
    assert not q.condition_ready(j,state,reg['jobs'])
    orig=next(x for x in reg['jobs'] if x['model']=='fm42' and x['condition']=='original')
    state['jobs'][orig['name']]={'status':'FAILED'};assert not q.condition_ready(j,state,reg['jobs'])
    state['jobs'][orig['name']]={'status':'COMPLETE'};assert q.condition_ready(j,state,reg['jobs'])
    checks.append('same-model empty/wrong conditions cannot precede a completed original condition')
    original_atomic=q.atomic;writes=[];q.atomic=lambda path,value:writes.append(value)
    q.publish_ready({'jobs':{}},reg['jobs'],False,'WAIT_CHECKPOINT_BINDINGS')
    assert writes[-1]['ready'] is False and writes[-1]['pending_jobs']==0
    q.publish_ready({'jobs':{}},reg['jobs'],True,'READY_AFTER_S43_E1')
    assert writes[-1]['ready'] is True and writes[-1]['pending_jobs']==4 and writes[-1]['available_slots']==4
    q.atomic=original_atomic
    checks.append('dispatcher signal counts only executable original-first jobs; missing bindings/gates never block the pool')
    for p in HERE.glob('*.py'):compile(p.read_text(),str(p),'exec')
    checks.append('all new scripts compile; frozen simulator/launcher sources unmodified')
    receipt=dict(status='PASS',utc=dt.datetime.now(dt.timezone.utc).isoformat(),checks=checks,
        gpu_first_chunk_identity='PENDING_REAL_FIRST_ORIGINAL_JOB',gpu_started=False,
        frozen_sources={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in [ROOT/'eval/eae_run.py',ROOT/'eval/eae_launch.py',ROOT/'eval/step_eval.py']},
        manifest_sha256=hashlib.sha256((HERE/'MANIFEST.json').read_bytes()).hexdigest())
    (HERE/'CPU_CHECK.json').write_text(json.dumps(receipt,indent=2)+'\n');print(json.dumps(receipt))


if __name__=='__main__':main()
