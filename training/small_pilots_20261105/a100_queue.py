"""Approved A100 pilots: 4-card smoke, 8-card formal stages, no data recopy."""
import argparse
import fcntl
import importlib.util
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
import time
import traceback

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
WORK = HERE/'runtime_a100'
ASSIGNMENT = HERE/'A100_ASSIGNMENT.json'
sys.path.insert(0, str(ROOT/'eval/gpu_pool_20261104'))
import admission
spec = importlib.util.spec_from_file_location('a100_pilot_durable_core', ROOT/'training/craft_20261031/craft_queue.py')
q = importlib.util.module_from_spec(spec)
spec.loader.exec_module(q)
q.HERE = HERE/'a100_exec'
q.PY = Path('/data/yandong.wang/workspace/shared/envs/openpi-fore-v2/bin/python')
HOST = next((key for key, value in admission.HOSTS.items() if value == socket.gethostname()), 'unknown')
NODE = WORK/'nodes'/HOST
NAMES = {arm:'sep2x2_20261105_'+label+'_s42' for arm,label in [('p','plain'),('c','componly'),('s','seponly')]}
NAMES['moda'] = 'moda_20261105_branchw_s42'
STEPS = {'smoke50':50, 's1':1000, 'main':4000}
CURRENT = {}


def read(path):
    try:return json.loads(Path(path).read_text())
    except FileNotFoundError:return {}


def state(phase, **values):
    metric = read(CURRENT.get('step_file', NODE/'missing.json'))
    values.setdefault('child_alive', bool(values.get('child') and q.alive(values['child'])))
    q.atomic(NODE/'CURRENT.json', dict({**CURRENT, **values}, phase=phase, utc=q.utc(), host=HOST,
        owner=q.identity(os.getpid()), step=metric.get('step', 0)))
q.state = state
q.checkpoint_events = lambda:None


def progress(message):
    NODE.mkdir(parents=True, exist_ok=True)
    with (NODE/'EVENTS.jsonl').open('a') as stream:
        stream.write(json.dumps(dict(utc=q.utc(), message=message))+'\n')
q.progress = progress


def assigned(arm):
    value = read(ASSIGNMENT)
    if arm in value.get('per_arm', {}):
        target = value['per_arm'][arm]
        return target.get('host') == HOST and target.get('remote_pause_verified') is True
    return (value.get('status') == 'ASSIGNED' and arm in value.get('arms', [])
        and value.get('host') == HOST and value.get('remote_pause_verified') is True)


def scale_priority():
    if HOST != 'a100-3':
        return False  # Expanded eight-card training is assigned to A100-3.
    scale = ROOT/'training/scaleup_20261104'
    manifest = read(scale/'DATA_MANIFEST.json')
    if not manifest.get('cf_demos'):
        return True
    ready = read(Path(manifest['cf_demos'])/'DATA_READY.json')
    return (ready.get('status') == 'READY' and ready.get('cf_path') == manifest['cf_demos']
        and read(scale/'runtime/EVAL_READY.json').get('status') != 'EVAL_READY')


def lease(cards):
    if not admission.decision(host_key=HOST)['allowed'] or scale_priority():return None
    directories = [ROOT/'validation/gpu_pool_20261104/host_gpu_locks'/socket.gethostname()]
    if HOST == 'a100-3':directories.append(ROOT/'validation/recovery_20261026')
    else:directories.append(ROOT/'validation/a100_pool_20261104/locks'/socket.gethostname())
    handles = []
    try:
        for directory in directories:
            directory.mkdir(parents=True, exist_ok=True)
            for card in cards:
                handle = (directory/f'gpu{card}.lock').open('a')
                handles.append(handle)
                fcntl.flock(handle, fcntl.LOCK_EX|fcntl.LOCK_NB)
        rows, busy, _ = q.gpu_snapshot()
        if any(rows[g][1] in busy or int(rows[g][3]) > 256 or int(rows[g][2]) < 70000 for g in cards):
            raise BlockingIOError('Occupied card or insufficient memory')
        if not admission.decision(host_key=HOST)['allowed'] or scale_priority():
            raise BlockingIOError('Admission or expanded-data priority changed')
        return handles
    except BlockingIOError:
        for handle in handles:handle.close()
        return None
    except BaseException:
        for handle in handles:handle.close()
        raise


def checkpoint(arm, stage='main'):
    name = NAMES[arm]+('_s1' if stage == 's1' else '')
    return ROOT/'checkpoints/pi05_aloha_full_base'/name/str(STEPS[stage])


def validate_stage(arm, stage, result, label=None):
    directory = WORK/'arms'/arm/'jobs'/(label or stage)
    metric = read(directory/'STEP.json')
    valid = result.get('status') == 'COMPLETE' and result.get('exit_code') == 0
    valid = valid and metric.get('step') == STEPS[stage] and metric.get('finite') is True
    if stage != 'smoke50':
        valid = valid and all((checkpoint(arm,stage)/name).exists() for name in ('_CHECKPOINT_METADATA','params/_METADATA'))
    receipt = dict(status='PASS' if valid else 'FAIL', arm=arm, stage=stage,
        expected_steps=STEPS[stage], actual_steps=metric.get('step'), finite=metric.get('finite'), utc=q.utc())
    q.atomic(directory/'ACCEPTANCE.json', receipt)
    return valid


def recover(arm, stage, label=None):
    directory = WORK/'arms'/arm/'jobs'/(label or stage)
    result = read(directory/'TERMINAL.json')
    if result:return result
    started = read(directory/'STARTED.json')
    if not started:return None
    while q.alive(started.get('owner', {})):
        state('ADOPTING', child=started['owner'], arm=arm, stage=stage)
        time.sleep(20)
    log = Path(started['log']).read_text(errors='replace')
    result = dict(started, status='COMPLETE' if read(directory/'EXIT.json').get('returncode') == 0 else 'FAILED',
        exit_code=read(directory/'EXIT.json').get('returncode'), recovered=True, finished_utc=q.utc(),
        oom=any(s in log.lower() for s in ('resource_exhausted','out of memory')))
    q.atomic(directory/'TERMINAL.json', result)
    return result


def outbound(arm, terminal):
    receipt = dict(status=terminal['status'], arm=arm, source_host=HOST,
        source_terminal=terminal, source_checkpoint=str(checkpoint(arm)), utc=q.utc(), checkpoint_ready=False)
    q.atomic(WORK/'arms'/arm/'OUTBOUND_EXTERNAL_RESULT.json', receipt)
    if terminal['status'] == 'COMPLETE':
        q.atomic(WORK/'eval_requests'/f'{arm}.json', dict(status='EVAL_READY', arm=arm,
            checkpoint=str(checkpoint(arm)), name=NAMES[arm], training_seed=42,
            total_updates=5000, stage_updates=4000, source_host=HOST,
            service='smallpilot_weighted', checkpoint_transfer_required=True, utc=q.utc()))
    if arm != 'p':
        return  # Non-P models evaluate locally; P's fixed transfer validates P only.
    with (WORK/'arms'/arm/'handoff_ensure.log').open('a') as out:
        subprocess.Popen(['/usr/bin/python3', '-u', '-B', str(HERE/'a100_handoff.py'), '--arm', arm],
            stdin=subprocess.DEVNULL, stdout=out, stderr=subprocess.STDOUT, start_new_session=True)


def run_stage(arm, stage, label, cards, claim):
    directory = WORK/'arms'/arm/'jobs'/label
    CURRENT.update(arm=arm, stage=stage, runner_label=label, total=STEPS[stage], gpus=cards,
        step_file=str(directory/'STEP.json'))
    result = recover(arm,stage,label)
    if result:return result
    while True:
        if not assigned(arm):
            state('WAIT_EXTERNAL_ASSIGNMENT', assignment=str(ASSIGNMENT))
            time.sleep(20);continue
        if scale_priority():
            state('WAIT_EXPANDED_DATA_PRIORITY')
            time.sleep(20);continue
        handles = lease(cards)
        if handles is None:
            state('WAIT_IDLE_GPU_GROUP', admission=admission.decision(host_key=HOST))
            time.sleep(20);continue
        break
    try:
        os.environ['CRAFT_PROGRESS_PATH'] = CURRENT['step_file']
        args = ['--arm',arm,'--stage','s1' if stage == 'smoke50' else stage,
            '--fsdp-devices',str(len(cards))]
        if stage == 'smoke50':args += ['--smoke-steps','50']
        return q.run_child(label,args,cards,[*handles,claim])
    finally:
        for handle in handles:handle.close()


def run(arms, smoke_cards, formal_cards):
    if HOST not in ('a100-1','a100-2','a100-3'):raise RuntimeError('A100 nodes only')
    NODE.mkdir(parents=True, exist_ok=True)
    with (NODE/'queue.lock').open('a') as guard:
        fcntl.flock(guard, fcntl.LOCK_EX|fcntl.LOCK_NB)
        for arm in arms:
            if read(WORK/'arms'/arm/'TERMINAL.json'):continue
            arm_dir = WORK/'arms'/arm
            arm_dir.mkdir(parents=True, exist_ok=True)
            with (arm_dir/'claim.lock').open('a') as claim:
                while True:
                    try:
                        fcntl.flock(claim, fcntl.LOCK_EX|fcntl.LOCK_NB)
                        break
                    except BlockingIOError:
                        active = []
                        for path in (arm_dir/'jobs').glob('*/STARTED.json'):
                            rec=read(path)
                            if q.alive(rec.get('owner',{})) and not (path.parent/'EXIT.json').exists():
                                active.append((path,rec))
                        if active:
                            path,rec=active[-1]
                            CURRENT.update(arm=arm,stage=path.parent.name,gpus=rec.get('gpus',[]),
                                step_file=str(path.parent/'STEP.json'),total=50 if path.parent.name.startswith('smoke50') else STEPS.get(path.parent.name))
                            state('ADOPTING_LIVE_TRAINER',child=rec['owner'],log=rec['log'])
                        else:state('WAIT_EXISTING_ARM_OWNER', arm=arm)
                        time.sleep(20)
                q.RUNTIME = arm_dir
                try:
                    for stage in STEPS:
                        cards = smoke_cards if stage == 'smoke50' else formal_cards
                        result = run_stage(arm,stage,stage,cards,claim)
                        if validate_stage(arm,stage,result):continue
                        if stage == 'smoke50' and len(cards) == 4 and result.get('oom') is True:
                            retry='smoke50_fsdp8_retry'
                            progress('4-card smoke OOM retained; retry 50 steps once on 8 free GPUs')
                            result=run_stage(arm,stage,retry,formal_cards,claim)
                            if validate_stage(arm,stage,result,retry):continue
                        raise RuntimeError('Stage failed: '+stage)
                    terminal = dict(status='COMPLETE', arm=arm, source_host=HOST,
                        final_checkpoint=str(checkpoint(arm)), total_updates=5000, utc=q.utc())
                except Exception:
                    terminal = dict(status='FAILED', arm=arm, source_host=HOST, utc=q.utc(), error=traceback.format_exc())
                finally:CURRENT.clear()
                q.atomic(arm_dir/'TERMINAL.json', terminal)
                outbound(arm,terminal)
        state('TRAINING_TERMINAL')


def supervise(arms, smoke_cards, formal_cards):
    NODE.mkdir(parents=True, exist_ok=True)
    with (NODE/'supervisor.lock').open('a') as guard:
        fcntl.flock(guard, fcntl.LOCK_EX|fcntl.LOCK_NB)
        for attempt in range(4):
            if all(read(WORK/'arms'/a/'TERMINAL.json') for a in arms):return
            with (NODE/f'controller_{time.time_ns()}.log').open('x') as out:
                child=subprocess.Popen(['/usr/bin/python3','-u','-B',str(Path(__file__)),
                    '--run','--arms',','.join(arms),'--smoke-gpus',','.join(map(str,smoke_cards)),
                    '--gpus',','.join(map(str,formal_cards))],stdin=subprocess.DEVNULL,
                    stdout=out,stderr=subprocess.STDOUT,start_new_session=True)
            while child.poll() is None:
                q.atomic(NODE/'SUPERVISOR.json',dict(status='RUNNING',utc=q.utc(),host=HOST,
                    owner=q.identity(os.getpid()),child=q.identity(child.pid),attempt=attempt))
                time.sleep(20)
            if child.returncode == 0:return
        state('NEEDS_ATTENTION',reason='CPU controller retry limit')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--run',action='store_true')
    parser.add_argument('--supervise',action='store_true')
    parser.add_argument('--arms',default='p')
    parser.add_argument('--smoke-gpus',default='0,1,2,3')
    parser.add_argument('--gpus',default='0,1,2,3,4,5,6,7')
    args = parser.parse_args()
    arms=args.arms.split(',');smoke=list(map(int,args.smoke_gpus.split(',')));formal=list(map(int,args.gpus.split(',')))
    if not arms or not set(arms)<=set(NAMES):parser.error('Unknown approved arm')
    for cards in (smoke,formal):
        if len(cards) not in (4,8) or len(set(cards)) != len(cards) or not set(cards)<=set(range(8)):
            parser.error('Use four/eight distinct physical GPU indices')
    if not args.run and not args.supervise:
        print(json.dumps(dict(status='PLAN_ONLY',host=HOST,arms=arms,smoke_gpus=smoke,formal_gpus=formal,
            runtime=str(WORK),assignment=str(ASSIGNMENT),expanded_priority_at_stage_boundaries=True)))
        return
    if args.supervise:return supervise(arms,smoke,formal)
    run(arms,smoke,formal)


if __name__ == '__main__':main()
