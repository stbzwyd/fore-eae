"""Finite H20 pilots: exact four idle GPUs, durable stage runners, shared arm claims."""
import argparse
import datetime
import fcntl
import importlib.util
import itertools
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
import time
import traceback
import external_assignment as external

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
SHARED = Path('/data/yandong.wang/workspace/fore/h20_shared_20261104')
WORK = SHARED/'training/small_pilots_20261105/runtime_h20'
POOL = SHARED/'validation/gpu_pool_20261104'
LEGACY = Path('/home/yandong.wang/a100root/data/yandong.wang/workspace/fore/v2/runs/20261020_eae')
sys.path.insert(0, str(ROOT/'eval/gpu_pool_20261104'))
import admission
spec = importlib.util.spec_from_file_location('pilot_h20_core', ROOT/'training/craft_20261031/craft_queue.py')
q = importlib.util.module_from_spec(spec); spec.loader.exec_module(q)
q.ROOT = SHARED
q.HERE = HERE/'h20_exec'
q.PY = Path('/data/yandong.wang/workspace/shared/envs/openpi-fore-v2/bin/python')
ARMS = ('p', 'c', 's', 'moda')
NAMES = {arm:'sep2x2_20261105_'+label+'_s42' for arm,label in [('p','plain'),('c','componly'),('s','seponly')]}
NAMES['moda']='moda_20261105_branchw_s42'
STAGES = ('smoke50', 's1', 'main')
STEPS = {'smoke50': 50, 's1': 1000, 'main': 4000}
HOST = next((h for h, name in admission.HOSTS.items() if name == socket.gethostname()), 'unknown')
NODE = WORK/'nodes'/HOST


def read(path):
    try: return json.loads(Path(path).read_text())
    except FileNotFoundError: return {}


def state(phase, **kwargs):
    metric = read(CURRENT_JOB.get('step_file', NODE/'missing.json'))
    kwargs.setdefault('step', metric.get('step', 0))
    kwargs.setdefault('child_alive', bool(kwargs.get('child') and q.alive(kwargs['child'])))
    q.atomic(NODE/'CURRENT.json', dict(phase=phase, utc=q.utc(), host=HOST,
        owner=q.identity(os.getpid()), lastheartbeat=q.utc(), **CURRENT_JOB, **kwargs))
q.state = state
CURRENT_JOB = {}


def inflight_stage(arm):
    if arm_terminal(arm):
        return False
    for stage in STAGES:
        directory = WORK/'arms'/arm/'jobs'/stage
        if (directory/'STARTED.json').exists() and not (directory/'EXIT.json').exists() and not (directory/'TERMINAL.json').exists():
            return True
    return False


def eligible(arm):
    owner = read(WORK/'arms'/arm/'OWNER.json')
    if owner.get('host') and owner['host'] != HOST and inflight_stage(arm):
        return False
    if arm == 'p':
        return True
    if not arm_terminal('p'):
        return False
    if arm != 'moda' or arm_terminal('s'):
        return True
    # ModA follows admission of S; it need not wait for S to finish.
    return bool(read(WORK/'arms/s/OWNER.json').get('host') and inflight_stage('s'))


def inflight_owned_stage():
    """Adopt the surviving durable trainer after a CPU-only queue upgrade."""
    for arm in ARMS:
        if read(WORK/'arms'/arm/'OWNER.json').get('host') != HOST:
            continue
        for stage in STAGES:
            directory = WORK/'arms'/arm/'jobs'/stage
            started = read(directory/'STARTED.json')
            if not started or (directory/'EXIT.json').exists():
                continue
            if q.alive(started.get('owner', {})):
                return arm, stage, started, directory
    return None


def refresh_gang():
    pending = []
    for arm in ARMS:
        if arm_terminal(arm): continue
        if inflight_stage(arm): continue
        if external.assigned_elsewhere(WORK, arm, HOST): continue
        if not eligible(arm):continue
        if arm=='s' and not (WORK/'S_READY.json').exists():continue
        try: claim = lock_file(WORK/'claims'/f'{arm}.lock')
        except BlockingIOError: continue
        else: claim.close(); pending.append(arm)
    q.atomic(WORK/'H204_GANG_REQUEST.json', dict(ready=bool(pending), pending_arms=pending,
        gpu_count=4, utc=q.utc(), reason='Approved small pilots; allow current evals to finish', owner_host=HOST))


def progress(message):
    NODE.mkdir(parents=True, exist_ok=True)
    with (NODE/'EVENTS.jsonl').open('a') as stream:
        stream.write(json.dumps(dict(utc=q.utc(), message=message), ensure_ascii=False)+'\n')
q.progress = progress
q.checkpoint_events = lambda: None


def checkpoint(arm, stage='main'):
    exp = NAMES[arm] + ('_s1' if stage == 's1' else '')
    return SHARED/'checkpoints/pi05_aloha_full_base'/exp/str(STEPS[stage])


def arm_terminal(arm):
    return read(WORK/'arms'/arm/'TERMINAL.json').get('status') in ('COMPLETE', 'FAILED')


def lock_file(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    handle = path.open('a')
    if os.fstat(handle.fileno()).st_uid == os.getuid(): os.fchmod(handle.fileno(), 0o666)
    try: fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BaseException: handle.close(); raise
    return handle


def acquire_gpus():
    if not admission.decision(host_key=HOST)['allowed']: return None
    rows, busy, _ = q.gpu_snapshot()
    free = [g for g in sorted(rows) if rows[g][1] not in busy and int(rows[g][3]) <= 256]
    for cards in itertools.combinations(free, 4):
        handles = []
        try:
            directories = [POOL/'host_gpu_locks'/socket.gethostname()]
            if HOST in ('h20-3', 'h20-4') and LEGACY.exists():
                directories += [LEGACY/'validation', LEGACY/'validation/recovery_20261026']
            for directory in directories:
                for card in cards: handles.append(lock_file(directory/f'gpu{card}.lock'))
            rows, busy, _ = q.gpu_snapshot()
            if any(rows[g][1] in busy or int(rows[g][3]) > 256 or int(rows[g][2]) < 70000 for g in cards):
                raise BlockingIOError('Actual GPU state changed after leases')
            if not admission.decision(host_key=HOST)['allowed']:
                raise BlockingIOError('Admission closed after lease acquisition')
            return list(cards), handles
        except BlockingIOError:
            for handle in handles: handle.close()
        except BaseException:
            for handle in handles: handle.close()
            raise
    return None


def finish_stage(arm, stage, result):
    directory = WORK/'arms'/arm/'jobs'/stage
    metric = read(directory/'STEP.json')
    valid = result.get('exit_code') == 0 and metric.get('step') == STEPS[stage] and metric.get('finite') is True
    if stage != 'smoke50':
        valid = valid and all((checkpoint(arm, stage)/p).exists() for p in ('_CHECKPOINT_METADATA', 'params/_METADATA'))
    result.update(status='COMPLETE' if valid else 'FAILED', expected_steps=STEPS[stage],
                  actual_steps=metric.get('step'), finite=metric.get('finite'), host=HOST)
    q.atomic(directory/'TERMINAL.json', result)
    return result


def recover_stage(arm, stage):
    directory = WORK/'arms'/arm/'jobs'/stage
    done = read(directory/'TERMINAL.json')
    if done: return done
    started = read(directory/'STARTED.json')
    if not started: return None
    # A live durable runner inherits the shared arm lock. Acquiring that lock
    # here proves no other host's trainer still owns this arm.
    exit_record = read(directory/'EXIT.json')
    result = dict(started, exit_code=exit_record.get('returncode'), recovered=True, finished_utc=q.utc())
    return finish_stage(arm, stage, result)


def emit_event(arm):
    q.atomic(WORK/'eval_requests'/f'{arm}.json', dict(status='EVAL_READY', arm=arm,
        checkpoint=str(checkpoint(arm)), name=NAMES[arm], training_seed=42,
        total_updates=5000, stage_updates=4000, host=HOST, utc=q.utc(),
        service='smallpilot_weighted',focus_marker='claude-focus-2x2-20261105'))


def run_arm(arm, claim, first_allocation):
    q.RUNTIME = WORK/'arms'/arm
    q.RUNTIME.mkdir(parents=True, exist_ok=True)
    q.atomic(q.RUNTIME/'OWNER.json', dict(host=HOST, owner=q.identity(os.getpid()), utc=q.utc()))
    allocation = first_allocation
    try:
        for stage in STAGES:
            previous = recover_stage(arm, stage)
            if previous:
                if previous.get('status') != 'COMPLETE':
                    raise RuntimeError('Prior stage failed: '+stage)
                continue
            while allocation is None:
                allocation = acquire_gpus()
                if allocation is None:
                    state('WAIT_FOUR_FREE' if admission.decision(host_key=HOST)['allowed'] else 'WAIT_NIGHT_WINDOW',
                          arm=arm, stage=stage, admission=admission.decision(host_key=HOST))
                    time.sleep(20)
            cards, handles = allocation
            try:
                os.environ['CRAFT_PROGRESS_PATH'] = str(q.RUNTIME/'jobs'/stage/'STEP.json')
                CURRENT_JOB.update(arm=arm, stage=stage, gpus=cards, total=STEPS[stage],
                    step_file=str(q.RUNTIME/'jobs'/stage/'STEP.json'))
                args = ['--arm', arm, '--stage', 's1' if stage == 'smoke50' else stage]
                if stage == 'smoke50': args += ['--smoke-steps', '50']
                result = finish_stage(arm, stage, q.run_child(stage, args, cards, [*handles, claim]))
            finally:
                # Keep the same four-card allocation through smoke/S1/main.
                # These are successive stages of one already admitted arm;
                # no unrelated evaluator can take a card between checkpoints.
                CURRENT_JOB.clear()
            if result['status'] != 'COMPLETE': raise RuntimeError(stage+' failed')
        q.atomic(q.RUNTIME/'TERMINAL.json', dict(status='COMPLETE', arm=arm, host=HOST, utc=q.utc()))
        emit_event(arm)
        refresh_gang()
    except Exception:
        q.atomic(q.RUNTIME/'TERMINAL.json', dict(status='FAILED', arm=arm, host=HOST,
            utc=q.utc(), error=traceback.format_exc(), preserved_attempts=True))
        progress('Pilot stopped: '+arm+'; inspect retained failure, continue independent arm')
    finally:
        refresh_gang()
        if allocation:
            for handle in allocation[1]: handle.close()


def run():
    if HOST not in ('h20-1', 'h20-2', 'h20-3', 'h20-4'):
        raise RuntimeError('H20 only; A100 queue retired')
    os.umask(0)
    NODE.mkdir(parents=True, exist_ok=True)
    with lock_file(NODE/'queue.lock'):
        while not all(arm_terminal(a) for a in ARMS):
            external.sync_results(WORK, NAMES)
            inflight = inflight_owned_stage()
            if inflight:
                arm, stage, started, directory = inflight
                CURRENT_JOB.update(arm=arm, stage=stage, gpus=started['gpus'], total=STEPS[stage],
                    step_file=str(directory/'STEP.json'))
                state('ADOPTING_'+stage, child=started['owner'], log=started['log'])
                refresh_gang()
                time.sleep(20)
                continue
            CURRENT_JOB.clear()
            if not (WORK/'DEPLOY_READY.json').exists():
                state('WAIT_ENVIRONMENT_DEPLOYMENT'); time.sleep(20); continue
            if not (WORK/'input_copy/b0_COMPLETE.json').exists():
                state('WAIT_SHARED_B0', copy=read(WORK/'input_copy/CURRENT.json')); time.sleep(20); continue
            refresh_gang()
            if not admission.decision(host_key=HOST)['allowed']:
                state('WAIT_NIGHT_WINDOW', admission=admission.decision(host_key=HOST)); time.sleep(20); continue
            allocated = False
            for arm in ARMS:
                if arm_terminal(arm): continue
                if external.assigned_elsewhere(WORK, arm, HOST): continue
                if not eligible(arm):continue
                if arm=='s' and not (WORK/'S_READY.json').exists():continue
                try: claim = lock_file(WORK/'claims'/f'{arm}.lock')
                except BlockingIOError: continue
                try:
                    if arm_terminal(arm): continue
                    if not eligible(arm): continue
                    if external.assigned_elsewhere(WORK, arm, HOST): continue
                    allocation = acquire_gpus()
                    if allocation is None: continue
                    allocated = True
                    refresh_gang()
                    run_arm(arm, claim, allocation)
                finally:
                    claim.close()
            if not allocated:
                pending = {a:external.assignment(WORK, a) for a in ARMS
                           if not arm_terminal(a) and external.assigned_elsewhere(WORK, a, HOST)}
                state('WAIT_EXTERNAL_TRAINING' if pending else 'WAIT_FOUR_FREE_OR_OTHER_HOST',
                      external_assignments=pending, arms={a:read(WORK/'arms'/a/'OWNER.json') for a in ARMS})
                time.sleep(20)
        state('TRAINING_TERMINAL', arms={a:read(WORK/'arms'/a/'TERMINAL.json') for a in ARMS})
        refresh_gang()


def supervise():
    os.umask(0); NODE.mkdir(parents=True, exist_ok=True)
    with lock_file(NODE/'supervisor.lock'):
        for attempt in range(4):
            if all(arm_terminal(a) for a in ARMS): return
            log = NODE/f'controller_{time.time_ns()}.log'
            with log.open('x') as out:
                child = subprocess.Popen(['/usr/bin/python3', '-u', '-B', str(HERE/'h20_queue.py'), '--run'],
                    stdin=subprocess.DEVNULL, stdout=out, stderr=subprocess.STDOUT, start_new_session=True)
            while child.poll() is None:
                if (WORK/'input_copy/b0_COMPLETE.json').exists() and (WORK/'DEPLOY_READY.json').exists(): refresh_gang()
                q.atomic(NODE/'SUPERVISOR.json', dict(status='RUNNING', host=HOST, utc=q.utc(),
                    owner=q.identity(os.getpid()), child=q.identity(child.pid), attempt=attempt))
                time.sleep(20)
            if child.returncode == 0: return
        state('NEEDS_ATTENTION', reason='Finite CPU restart budget exhausted')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(); parser.add_argument('--run', action='store_true'); parser.add_argument('--supervise', action='store_true')
    args = parser.parse_args()
    if args.supervise: supervise()
    elif args.run: run()
    else: print(json.dumps(dict(host=HOST, runtime=str(WORK), arms=ARMS, gpu_count=4, admission=admission.decision(host_key=HOST))))
