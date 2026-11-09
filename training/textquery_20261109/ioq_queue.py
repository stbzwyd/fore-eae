"""One authorized IOQ run on the first H20 host with four genuinely idle GPUs."""
import argparse
import fcntl
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import socket
import subprocess
import time
import traceback

os.umask(0)  # This new H20 project subtree is shared by the two node UIDs.
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[1]
COVERAGE=ROOT/'training/coverage_20261109'
RUNTIME=HERE/'runtime';HOST=socket.gethostname()
NAME='ioq_20261109_bn32_s42'
spec=importlib.util.spec_from_file_location('ioq_existing_coverage_worker',COVERAGE/'worker.py')
w=importlib.util.module_from_spec(spec);spec.loader.exec_module(w)
w.HERE=HERE;w.RUNTIME=RUNTIME;w.core.HERE=HERE
core=w.core


def release_b_priority(status='IOQ_ASSIGNED_B_ELIGIBLE_AGAIN'):
    """IOQ owns its four GPU leases before B can become eligible again."""
    name='small8_20261109_bn_s43';directory=COVERAGE/'runtime/jobs'/name
    with (directory/'job.lock').open('a') as lock:
        try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:return
        assigned=w.read(directory/'ASSIGNED.json')
        if assigned.get('host')!='external:ioq_priority':return
        ready=w.read(COVERAGE/'READY_H20.json')
        if ready.get('jobs',{}).get(name,{}).get('status')!='WAIT_IOQ_FIRST_FOUR_GPUS':return
        old=w.read(directory/'PRE_IOQ_READY.json')
        if not old:return
        (directory/'ASSIGNED.json').rename(directory/'ASSIGNED.ioq_priority_reservation.json')
        ready['jobs'][name]=old
        core.atomic(COVERAGE/'READY_H20.json',ready)
        core.atomic(HERE/'B_PRIORITY_RELEASED.json',dict(status=status,
            utc=core.utc(),host=HOST,job=NAME,b_job=name))


def checkpoint_event(job):
    directory=RUNTIME/'jobs'/NAME
    if w.read(directory/'jobs/main/TERMINAL.json').get('status')!='COMPLETE':return
    cp=w.SHARED/'checkpoints/pi05_aloha_full_base'/NAME/'9000'
    if not ((cp/'params/_METADATA').is_file() and (cp/'_CHECKPOINT_METADATA').is_file() and (cp/'assets').is_dir()):return
    event=dict(status='EVAL_READY',utc=core.utc(),name=NAME,group='IOQ',checkpoint=str(cp),
        model='bottleneck',query_count=32,training_seed=42,stage_steps=9000,total_steps=10000,
        manifest=job['manifest'],panels=job['eval_panels'],held8_locked=True,
        evaluation_hosts=['a100-1','a100-2','a100-3'],source_host=HOST,source_cluster='h20',
        service=str(HERE/'serve.py'),preserves_original_results=True)
    for target in [RUNTIME/'eval_requests'/f'{NAME}.json',COVERAGE/'runtime/eval_requests'/f'{NAME}.json']:
        if not target.exists():core.atomic(target,event)


w.checkpoint_event=checkpoint_event


def run():
    if not HOST.startswith('dsw-'):raise ValueError('IOQ is allocated only to H20; A100 curveall priority remains intact')
    directory=RUNTIME/'jobs'/NAME;directory.mkdir(parents=True,exist_ok=True)
    node=RUNTIME/'nodes'/HOST;node.mkdir(parents=True,exist_ok=True)
    with (node/'controller.lock').open('a') as guard:
        fcntl.flock(guard,fcntl.LOCK_EX|fcntl.LOCK_NB)
        receipt=w.read(HERE/'CONFIG_IOQ_READY.json')
        if receipt.get('status')!='PASS' or receipt.get('name')!=NAME:raise RuntimeError('IOQ config receipt missing')
        if hashlib.sha256((HERE/'textquery_model.py').read_bytes()).hexdigest()!=receipt['tested_model_sha256']:
            raise RuntimeError('Model differs from the three passing forward checks')
        job=w.read(HERE/'REGISTRY.json')['jobs'][0]
        os.environ['COVERAGE_SOURCE_MAP']=json.dumps(w.read(COVERAGE/'SOURCE_MAP_H20.json'))
        while True:
            terminal=w.read(directory/'TERMINAL.json')
            if terminal:
                core.atomic(node/'CURRENT.json',dict(phase=terminal['status'],utc=core.utc(),job=NAME));return
            with (directory/'job.lock').open('a') as lock:
                try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
                except BlockingIOError:
                    core.atomic(node/'CURRENT.json',dict(phase='WAIT_EXISTING_IOQ_OWNER',utc=core.utc(),job=NAME,owner=core.identity(os.getpid())))
                    time.sleep(15);continue
                assigned=w.read(directory/'ASSIGNED.json')
                if assigned and assigned.get('host')!=HOST:
                    core.atomic(node/'CURRENT.json',dict(phase='IOQ_ASSIGNED_OTHER_HOST',utc=core.utc(),assignment=assigned));return
                gpus,handles=w.claim_gpu()
                if not handles:
                    cards,busy,apps=core.gpu_snapshot()
                    core.atomic(node/'CURRENT.json',dict(phase='WAIT_FOUR_TRULY_IDLE_GPUS',utc=core.utc(),job=NAME,
                        host=HOST,owner=core.identity(os.getpid()),cards=cards,busy_uuids=sorted(busy)))
                else:
                    try:
                        core.atomic(directory/'ASSIGNED.json',dict(utc=core.utc(),host=HOST,gpus=gpus,
                            owner=core.identity(os.getpid()),job=job,authorization='claude-ioq-arm-20261109'))
                        release_b_priority()
                        core.atomic(node/'CURRENT.json',dict(phase='RUNNING_SMOKE_THEN_FORMAL',utc=core.utc(),host=HOST,
                            job=NAME,gpus=gpus,owner=core.identity(os.getpid())))
                        w.execute(job,gpus,handles,lock)
                    except Exception:
                        core.atomic(directory/'TERMINAL.json',dict(status='FAILED',utc=core.utc(),host=HOST,error=traceback.format_exc()))
                        w.event('IOQ stopped on actual training error; original failure retained',job=NAME)
                    finally:
                        for handle in handles:handle.close()
                    return
            time.sleep(15)


def supervise():
    node=RUNTIME/'nodes'/HOST;node.mkdir(parents=True,exist_ok=True)
    with (node/'supervisor.lock').open('a') as guard:
        fcntl.flock(guard,fcntl.LOCK_EX|fcntl.LOCK_NB)
        for attempt in range(4):
            with (node/f'controller_{time.time_ns()}.log').open('x') as log:
                child=subprocess.Popen(['/usr/bin/python3','-B','-u',str(Path(__file__)),'--run'],
                    stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT)
            while child.poll() is None:
                core.atomic(node/'SUPERVISOR.json',dict(status='RUNNING_CPU_SUPERVISOR',utc=core.utc(),
                    owner=core.identity(os.getpid()),child=core.identity(child.pid),attempt=attempt))
                time.sleep(20)
            if child.returncode==0:return
        core.atomic(node/'SUPERVISOR.json',dict(status='NEEDS_ATTENTION',utc=core.utc(),reason='Three CPU recoveries exhausted'))
        directory=RUNTIME/'jobs'/NAME
        with (directory/'job.lock').open('a') as joblock:
            try:fcntl.flock(joblock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            except BlockingIOError:return
            if not (directory/'TERMINAL.json').exists():
                core.atomic(directory/'TERMINAL.json',dict(status='FAILED',utc=core.utc(),host=HOST,
                    failure_kind='CPU_CONTROLLER_RESTART_LIMIT',training_started=bool(w.read(directory/'ASSIGNED.json'))))
            release_b_priority('IOQ_CONTROLLER_FAILED_B_ELIGIBLE_AGAIN')


def start():
    node=RUNTIME/'nodes'/HOST;node.mkdir(parents=True,exist_ok=True)
    old=w.read(node/'STARTED.json')
    if core.alive(old.get('owner',{})):print(json.dumps(dict(old,status='EXISTING')));return
    with (node/'supervisor.log').open('a') as log:
        child=subprocess.Popen(['/usr/bin/python3','-B','-u',str(Path(__file__)),'--supervise'],
            stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
    value=dict(status='CPU_WAITING_CONTROLLER_STARTED',host=HOST,utc=core.utc(),owner=core.identity(child.pid),job=NAME)
    core.atomic(node/'STARTED.json',value);print(json.dumps(value))


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--start',action='store_true');parser.add_argument('--run',action='store_true');parser.add_argument('--supervise',action='store_true');args=parser.parse_args()
    if args.start:start()
    elif args.run:run()
    elif args.supervise:supervise()
    else:print(json.dumps(dict(name=NAME,registered=w.read(HERE/'REGISTRY.json'),gpu_started=False)))
