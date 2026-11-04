"""Finite approved4-GPU H20 smoke20 -> independent S1 -> FM-only control."""
import argparse
import fcntl
import importlib.util
import json
import os
from pathlib import Path
import socket
import subprocess
import time
import traceback

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
spec=importlib.util.spec_from_file_location('h20_bottleneck_queue_helpers',HERE/'h20/helpers/training/craft_20261031/craft_queue.py')
q=importlib.util.module_from_spec(spec);spec.loader.exec_module(q)
q.ROOT=ROOT;q.HERE=HERE/'h20';q.RUNTIME=HERE/'runtime_h20'
q.PY=Path('/data/yandong.wang/workspace/shared/envs/openpi-fore-v2/bin/python')
GPU_COUNT=4
SMOKE_LABEL='smoke20_retry_provenance_20261104'
SOURCE=Path('/data/yandong.wang/workspace/fore/v2/runs/20261020_eae')
native_state=q.state
def state(phase,**kwargs):
    kwargs.setdefault('selected_gpus',getattr(q,'selected_gpus',[]))
    return native_state(phase,**kwargs)
q.state=state

def acquire(cards, snapshot):
    # The existing H20 eval controllers honor both of these namespace-local
    # lock families. Inherit them into the durable runner and trainer.
    handles=[]
    try:
        for card in cards:
            for directory in [SOURCE/'validation',SOURCE/'validation/recovery_20261026']:
                directory.mkdir(parents=True,exist_ok=True)
                handle=(directory/f'gpu{card}.lock').open('a');handles.append(handle)
                fcntl.flock(handle,fcntl.LOCK_EX|fcntl.LOCK_NB)
        rows,busy,_=snapshot
        if any(rows[g][1] in busy or int(rows[g][3])>256 for g in cards):
            raise BlockingIOError('GPU occupied in the current allocation scan')
        q.atomic(q.RUNTIME/'GPU_RESERVATION.json',dict(gpus=cards,utc=q.utc(),
            owner=q.identity(os.getpid()),lock_paths=[x.name for x in handles],
            reason='Use any four idle approved H20-4 cards; preserve FSDP4 and batch64'))
        return handles
    except BlockingIOError:
        for handle in handles:handle.close()
        return None
    except Exception:
        for handle in handles:handle.close()
        raise
q.acquire=acquire

def read(p):return json.loads(p.read_text()) if p.exists() else {}
def progress(text):
    q.RUNTIME.mkdir(parents=True,exist_ok=True)
    with (q.RUNTIME/'EVENTS.jsonl').open('a') as f:f.write(json.dumps(dict(utc=q.utc(),message=text),ensure_ascii=False)+'\n')
q.progress=progress

def checkpoints():
    cp=ROOT/'checkpoints/pi05_aloha_full_base/craft_20261104_obj14_fmonly_s43/4000'
    out=q.RUNTIME/'eval_requests/control4000.json'
    if not out.exists() and all((cp/p).exists() for p in ['_CHECKPOINT_METADATA','params/_METADATA']):
        q.atomic(out,dict(status='READY_FOR_H20_DEV',checkpoint=str(cp),utc=q.utc(),
            required=['same-machine FM42 and control_s42/4000','E0 dev rep0/rep1','screen2 E1']))
q.checkpoint_events=checkpoints

def finish(label,result):
    path=q.RUNTIME/'jobs'/label; step=read(path/'STEP.json')
    expect=20 if label.startswith('smoke20') else {'s1':1000,'control':4000}[label]
    good=result.get('exit_code')==0 and step.get('finite') is True and step.get('step')==expect
    result.update(status='COMPLETE' if good else 'FAILED',expected_steps=expect,durable_step=step.get('step'))
    q.atomic(path/'TERMINAL.json',result);return result

def run():
    if not socket.gethostname().startswith('dsw-256313-'):raise RuntimeError('H20-4 only')
    q.RUNTIME.mkdir(parents=True,exist_ok=True)
    (ROOT/'validation/recovery_20261026').mkdir(parents=True,exist_ok=True)
    with (q.RUNTIME/'queue.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        for job in sorted((q.RUNTIME/'jobs').glob('*')):
            if (job/'TERMINAL.json').exists() or not (job/'STARTED.json').exists():continue
            receipt=read(job/'STARTED.json')
            while q.alive(receipt['owner']):
                q.state('ADOPTING_'+job.name,child=receipt['owner']);checkpoints();time.sleep(20)
            exit_record=read(job/'EXIT.json')
            if 'returncode' not in exit_record:raise RuntimeError('No durable exit for '+str(job))
            finish(job.name,dict(receipt,exit_code=exit_record['returncode'],adopted=True))
        handles=None
        while handles is None:
            # One GPU snapshot per allocation pass; the existing scheduler
            # lock families arbitrate the subsequent reservation.
            snapshot=q.gpu_snapshot();rows,busy,apps=snapshot
            free=[i for i in sorted(rows) if rows[i][1] not in busy and int(rows[i][3])<=256]
            gpus=free[:GPU_COUNT] if len(free)>=GPU_COUNT else []
            if gpus:handles=q.acquire(gpus,snapshot)
            if handles is None:
                q.state('WAIT_GPU',allocation='any4',required_gpus=GPU_COUNT,
                    free_gpus=free,selected_gpus=[],cards=rows,compute_apps=apps)
                time.sleep(20)
        q.selected_gpus=gpus
        q.state('GPU_RESERVED',allocation='any4',gpus=gpus)
        try:
            for label,args in [(SMOKE_LABEL,['--stage','s1','--smoke','20']),('s1',['--stage','s1']),('control',['--stage','control'])]:
                os.environ['CRAFT_PROGRESS_PATH']=str(q.RUNTIME/'jobs'/label/'STEP.json')
                result=finish(label,q.run_child(label,args,gpus,handles))
                if result['status']!='COMPLETE':raise RuntimeError(label+' failed; receipt retained')
                checkpoints()
            q.state('TRAINING_COMPLETE')
        finally:
            for handle in handles:handle.close()

def supervise():
    q.RUNTIME.mkdir(parents=True,exist_ok=True)
    with (q.RUNTIME/'supervisor.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        for attempt in range(4):
            phase=read(q.RUNTIME/'CURRENT.json').get('phase')
            if phase in ['TRAINING_COMPLETE','NEEDS_ATTENTION']:
                q.atomic(q.RUNTIME/'SUPERVISOR.json',dict(status='STOPPED_'+phase,utc=q.utc(),owner=q.identity(os.getpid())))
                return
            with (q.RUNTIME/f'controller_{time.time_ns()}.log').open('x') as log:
                p=subprocess.Popen(['/usr/bin/python3','-u','-B',str(HERE/'h20_queue.py'),'--run'],stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT)
                while p.poll() is None:
                    q.atomic(q.RUNTIME/'SUPERVISOR.json',dict(status='RUNNING',utc=q.utc(),owner=q.identity(os.getpid()),child=q.identity(p.pid),attempt=attempt))
                    time.sleep(20)
                if p.returncode==0:
                    q.atomic(q.RUNTIME/'SUPERVISOR.json',dict(status='COMPLETE',utc=q.utc()));return
        q.state('NEEDS_ATTENTION',error='Controller retry limit')
        q.atomic(q.RUNTIME/'SUPERVISOR.json',dict(status='STOPPED_RETRY_LIMIT',utc=q.utc(),owner=q.identity(os.getpid())))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--run',action='store_true');p.add_argument('--supervise',action='store_true');a=p.parse_args()
    if a.supervise:supervise()
    elif a.run:
        try:run()
        except Exception:
            q.state('NEEDS_ATTENTION',error=traceback.format_exc());progress('Queue stopped; see CURRENT.json');raise
    else:print('H20-4 any4 idle GPUs: smoke20 -> S1 seed43/1000 -> control seed43/4000; batch64 FSDP4')
