"""Approved CRAFT control4000/AUX03 extension; original transport unchanged.

Transport reuses the audited 256-MiB SHA implementation. The three new keys,
source checkpoints and target evaluation names are distinct from old CRAFT.
"""
import argparse
import datetime
import fcntl
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import traceback

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
OLD = ROOT/'transfers/craft_20261101/handoff.py'
spec = importlib.util.spec_from_file_location('craft_objective_transport_base',OLD)
transport = importlib.util.module_from_spec(spec)
spec.loader.exec_module(transport)
atomic,utc = transport.atomic,transport.utc
REVISION = 'obj14_tmask_20261101'
EVENTS = {
    'obj14_full_4000':dict(event='full_4000',stage='full',step=4000,experiment='craft_20261101_obj14_full_s42'),
    'obj14_full_9000':dict(event='full_9000',stage='full',step=9000,experiment='craft_20261101_obj14_full_s42'),
    'obj14_control_4000':dict(event='control_4000',stage='control',step=4000,experiment='craft_20261101_obj14_fmonly_s42'),
    'obj14_aux03_4000':dict(event='aux03_4000',stage='aux03',step=4000,experiment='craft_20261102_obj14_aux03_s42'),
    'obj14_aux03_9000':dict(event='aux03_9000',stage='aux03',step=9000,experiment='craft_20261102_obj14_aux03_s42'),
}
EXPECTED = set(EVENTS)


def event_path(key):
    return ROOT/'training/craft_20261101_objective_fix/runtime/eval_requests'/(EVENTS[key]['event']+'.json')


def checkpoint_path(key):
    row = EVENTS[key]
    return ROOT/'checkpoints/pi05_aloha_full_base'/row['experiment']/str(row['step'])


def validate_event(key,event):
    row = EVENTS[key]
    if (Path(event['checkpoint']) != checkpoint_path(key) or
        event.get('objective_revision') != REVISION or
        event.get('experiment') != row['experiment'] or event.get('stage') != row['stage'] or
        event.get('steps') != row['step'] or event.get('status') != 'READY_FOR_H20_DEV'):
        raise ValueError('Source event identity differs from fixed objective checkpoint: '+key)


def append_job(registry,key,cp,receipt,kind,rep):
    directory=ROOT/'eval/craft_h20_20261101'
    template=json.loads((directory/'TEMPLATES.json').read_text())[kind]
    name=f'craftdev_20261101_{key}_{kind}_r{rep}'
    if any(j['name']==name for j in registry['jobs']):return False
    job=dict(template)
    job.update(name=name,case=key,model_group=key,replicate=rep,
        out=str(ROOT/'eval/results'/name),batch_id=registry['batch_id'],
        panel='dev_odd' if kind=='e0' else 'screen2',
        episodes=list(range(1,20,2)) if kind=='e0' else list(range(20,40)),
        schedule_priority=[0 if kind=='e0' else 1,len(registry['jobs']),rep],
        wait_original_drop15=False,port_base=63300+10*len(registry['jobs']),
        checkpoint=str(cp),checkpoint_receipt=str(receipt),service='craft',
        checkpoint_layout='native',checkpoint_evidence=[],objective_revision=REVISION,
        training_experiment=EVENTS[key]['experiment'])
    registry['jobs'].append(job)
    return True


def finish_seal(registry):
    registry['sealed']=EXPECTED.issubset(registry['received']) and all(
        len([j for j in registry['jobs'] if j.get('model_group')==key])==3 for key in EXPECTED)


def register(key,cp,receipt):
    if key not in EXPECTED or Path(cp)!=checkpoint_path(key):raise ValueError('Checkpoint identity mismatch')
    directory=ROOT/'eval/craft_h20_20261101';path=directory/'REGISTRY.json'
    with (directory/'registration.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX);registry=json.loads(path.read_text())
        if registry['batch_id']!='h20_craft_dev_20261101' or registry['machine']!='h20-4':raise ValueError('Wrong dev batch')
        base=[j for j in registry['jobs'] if j.get('model_group')=='fm42']
        if len(base)!=3:raise ValueError('Expected existing three FM jobs')
        existing=[j for j in registry['jobs'] if j.get('model_group')==key]
        if any(j['checkpoint']!=str(cp) for j in existing):raise ValueError('Existing checkpoint differs')
        baseline_sha=hashlib.sha256(json.dumps(base,sort_keys=True).encode()).hexdigest()
        for rep in (0,1):append_job(registry,key,cp,receipt,'e0',rep)
        if key not in registry['received']:registry['received'].append(key)
        finish_seal(registry);atomic(path,registry)
        atomic(HERE/'registrations'/(key+'.json'),dict(status='REGISTERED_E0_E1_DEFERRED',utc=utc(),key=key,
            checkpoint=str(cp),receipt=str(receipt),baseline_unchanged_sha256=baseline_sha,
            names=[j['name'] for j in registry['jobs'] if j.get('model_group')==key]))
        return registry


def advance():
    directory=ROOT/'eval/craft_h20_20261101';path=directory/'REGISTRY.json'
    with (directory/'registration.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX);registry=json.loads(path.read_text())
        state=json.loads((directory/'runtime/state.json').read_text())
        added=[];waiting=[]
        for key in EXPECTED.intersection(registry['received']):
            names=[f'craftdev_20261101_{key}_e0_r{rep}' for rep in (0,1)]
            e1=f'craftdev_20261101_{key}_e1_r0'
            if any(j['name']==e1 for j in registry['jobs']):continue
            states=[state.get('jobs',{}).get(n,{}).get('status') for n in names]
            # A technical E0 failure is retained and does not permanently block
            # the independently runnable standard-task evaluation.
            if not all(s in ('COMPLETE','FAILED') for s in states):waiting.append(dict(key=key,e0_states=states));continue
            e0=next(j for j in registry['jobs'] if j['name']==names[0])
            append_job(registry,key,e0['checkpoint'],e0['checkpoint_receipt'],'e1',0);added.append(e1)
        finish_seal(registry);atomic(path,registry)
        return dict(ok=True,added_e1=added,waiting_e0=waiting,sealed=registry['sealed'],registered_jobs=len(registry['jobs']))


def wire_transport():
    transport.HERE = HERE
    transport.ROOT = ROOT
    transport.EXPECTED = EXPECTED
    transport.register = register


wire_transport()


def verify_package():
    proof = json.loads((HERE/'CPU_ACCEPTANCE.json').read_text())
    if proof.get('status')!='PASS':
        raise RuntimeError('Objective transfer CPU contracts have not passed')
    for name,digest in proof['source_sha256'].items():
        if hashlib.sha256((ROOT/name).read_bytes()).hexdigest()!=digest:
            raise RuntimeError('Objective transfer source changed: '+name)


def identity(pid):
    p=Path('/proc',str(pid));stat=p.joinpath('stat').read_text().rsplit(')',1)[1].split()
    return dict(pid=pid,start_ticks=int(stat[19]),argv=p.joinpath('cmdline').read_bytes().decode().split('\0')[:-1])


def watch():
    verify_package()
    with (HERE/'watch.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        done={p.stem for p in (HERE/'completed').glob('*.json')}
        failed={p.stem for p in (HERE/'failed').glob('*.json')}
        retries={};deadline=time.monotonic()+72*3600
        while time.monotonic()<deadline:
            for key in EVENTS:
                event=event_path(key)
                if key in done|failed or not event.exists():continue
                try:
                    body=json.loads(event.read_text());validate_event(key,body)
                    result=transport.transfer(key,body)
                    atomic(HERE/'completed'/(key+'.json'),dict(result,utc=utc()));done.add(key)
                except Exception:
                    error=traceback.format_exc()
                    atomic(HERE/'errors'/f'{key}_{time.time_ns()}.json',dict(error=error,utc=utc()))
                    atomic(HERE/'STATE.json',dict(status='RETRY_EXISTING_CHANNEL',key=key,error=error,utc=utc()))
                    retries[key]=retries.get(key,0)+1
                    if retries[key]>=4:
                        failed.add(key);atomic(HERE/'failed'/(key+'.json'),dict(status='FAILED_RETRIES_EXHAUSTED',error=error,utc=utc()))
                    time.sleep(30)
            try:
                advanced=transport.remote(dict(action='advance'))
            except Exception:
                error=traceback.format_exc();atomic(HERE/'errors'/f'advance_{time.time_ns()}.json',dict(error=error,utc=utc()))
                atomic(HERE/'STATE.json',dict(status='RETRY_EXISTING_CHANNEL',completed=sorted(done),failed=sorted(failed),error=error,utc=utc()))
                time.sleep(30);continue
            finished=(done|failed==EXPECTED and not advanced.get('waiting_e0'))
            atomic(HERE/'STATE.json',dict(status='COMPLETE_WITH_FAILURES' if finished and failed else 'COMPLETE' if finished else 'WAIT_E0_FOR_E1' if done|failed==EXPECTED else 'WAIT_CHECKPOINT',
                objective_revision=REVISION,source_outbox=str(event_path(next(iter(EVENTS))).parent),
                completed=sorted(done),failed=sorted(failed),e1_registration=advanced,owner=identity(os.getpid()),utc=utc()))
            if finished:return
            time.sleep(20)


def supervise():
    verify_package()
    with (HERE/'supervisor.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        for attempt in range(4):
            path=HERE/'STATE.json';state=json.loads(path.read_text()) if path.exists() else {}
            if state.get('status') in ('COMPLETE','COMPLETE_WITH_FAILURES'):return
            with (HERE/f'watch_{time.time_ns()}.log').open('x') as log:
                child=subprocess.Popen([sys.executable,'-u','-B',str(Path(__file__)),'watch'],stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT)
                born=time.time()
                while child.poll() is None:
                    state=json.loads(path.read_text()) if path.exists() else {}
                    atomic(HERE/'SUPERVISOR.json',dict(status='RUNNING',owner=identity(os.getpid()),child=identity(child.pid),attempt=attempt,utc=utc()))
                    stamp=datetime.datetime.fromisoformat(state['utc']).timestamp() if state.get('utc') else born
                    if time.time()-max(stamp,born)>1200:child.terminate();child.wait(timeout=30);break
                    time.sleep(20)
                if child.returncode==0:return
        atomic(HERE/'SUPERVISOR.json',dict(status='RESTART_LIMIT',utc=utc()))


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('mode',choices=['watch','receive','supervise','inspect'])
    parser.add_argument('--request');args=parser.parse_args()
    if args.mode=='watch':watch()
    elif args.mode=='supervise':supervise()
    elif args.mode=='inspect':print(json.dumps(dict(events={k:dict(v,path=str(event_path(k)),checkpoint=str(checkpoint_path(k))) for k,v in EVENTS.items()},status='NO_PROCESS_STARTED'),indent=2))
    else:
        try:
            verify_package()
            request=json.loads(args.request)
            result=advance() if request.get('action')=='advance' else transport.receive(request)
        except Exception:result=dict(ok=False,error=traceback.format_exc())
        print(json.dumps(result),flush=True)
