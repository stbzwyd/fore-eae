"""Finite approved coverage/seed/sweep queue on H20; four real idle GPUs/job.

One shared per-job flock survives controller failure in the durable trainer.
Workers never terminate unrelated jobs or remove another process's lock inode.
"""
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
SHARED = Path('/data/yandong.wang/workspace/fore/h20_shared_20261104')
RUNTIME = HERE/'runtime'
HOST = socket.gethostname()
sys.path.insert(0, str(ROOT/'eval/gpu_pool_20261104'))
import admission as gpu_admission
spec = importlib.util.spec_from_file_location('coverage_queue_core', ROOT/'training/craft_20261031/craft_queue.py')
core = importlib.util.module_from_spec(spec)
spec.loader.exec_module(core)
core.HERE = HERE


def read(path):
    try:
        return json.loads(Path(path).read_text())
    except FileNotFoundError:
        return {}


def event(message, **extra):
    RUNTIME.mkdir(parents=True, exist_ok=True)
    with (RUNTIME/'events.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        with (RUNTIME/'EVENTS.jsonl').open('a') as out:
            out.write(json.dumps(dict(utc=core.utc(), host=HOST, message=message, **extra), ensure_ascii=False)+'\n')


core.progress = event


def acquire(gpus):
    if not gpu_admission.allow_new_work():
        return None
    handles = []
    try:
        directory = SHARED/'validation/gpu_pool_20261104/host_gpu_locks'/HOST
        directory.mkdir(parents=True, exist_ok=True)
        for gpu in gpus:
            handle = (directory/f'gpu{gpu}.lock').open('a')
            handles.append(handle)
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        cards, busy, _ = core.gpu_snapshot()
        if any(cards[g][1] in busy or int(cards[g][3]) > 256 or int(cards[g][2]) < 70000 for g in gpus):
            raise BlockingIOError('Not genuinely idle')
        if not gpu_admission.allow_new_work():
            raise BlockingIOError('Host paused before a new GPU lease completed')
        return handles
    except BlockingIOError:
        for handle in handles:
            handle.close()
        return None
    except BaseException:
        for handle in handles:
            handle.close()
        raise


def claim_gpu():
    # Only new leases are gated; execute retains existing leases across stages.
    if not gpu_admission.allow_new_work():
        return None, []
    cards, busy, _ = core.gpu_snapshot()
    idle = [g for g in sorted(cards) if cards[g][1] not in busy and int(cards[g][3]) <= 256]
    if len(idle) < 4:
        return None, []
    # Standard host locks are checked again after taking every lease.
    import itertools
    for group in itertools.combinations(idle, 4):
        handles = acquire(list(group))
        if handles:
            return list(group), handles
    return None, []


def recover_stage(directory):
    if (directory/'TERMINAL.json').exists():
        return
    started = read(directory/'STARTED.json')
    if not started:
        return
    ex = read(directory/'EXIT.json')
    if not ex:
        # Lock inheritance prevents claiming a still-running trainer. A missing
        # durable exit after acquiring the lock needs human diagnosis, not retry.
        raise RuntimeError('Prior attempt has no durable exit: '+str(directory))
    output = Path(started['log']).read_text(errors='replace')
    finite = not bool(core.re.search(r'(?:loss|grad_norm|craft_[a-z_]+)\s*[=:]\s*(?:nan|[+-]?inf)\b', output, core.re.I))
    core.atomic(directory/'TERMINAL.json', dict(started, status='COMPLETE' if ex['returncode'] == 0 and finite else 'FAILED',
        exit_code=ex['returncode'], finite_logged_metrics=finite, recovered_from_durable_runner=True, finished_utc=core.utc()))


def checkpoint_event(job):
    checkpoint = SHARED/'checkpoints/pi05_aloha_full_base'/job['name']/'9000'
    receipt = RUNTIME/'eval_requests'/f"{job['name']}.json"
    if not receipt.exists() and (checkpoint/'_CHECKPOINT_METADATA').exists() and (checkpoint/'params/_METADATA').exists():
        core.atomic(receipt, dict(status='EVAL_READY', utc=core.utc(), name=job['name'], group=job['group'],
            checkpoint=str(checkpoint), model=job['model'], query_count=job['query_count'],
            training_seed=job['seed'], stage_steps=9000, total_steps=10000,
            manifest=job['manifest'], panels=job['eval_panels'], held8_locked=job['group'] in ('C', 'D'),
            evaluation_hosts=['a100-1', 'a100-2', 'a100-3'], source_host=HOST,
            service=str(HERE/'serve_coverage.py'), preserves_original_results=True))
        event('Final checkpoint ready for A100 evaluation', job=job['name'], receipt=str(receipt))


def execute(job, gpus, handles, joblock):
    directory = RUNTIME/'jobs'/job['name']
    directory.mkdir(parents=True, exist_ok=True)
    core.RUNTIME = directory
    core.checkpoint_events = lambda: checkpoint_event(job)
    core.atomic(directory/'ASSIGNED.json', dict(utc=core.utc(), host=HOST, gpus=gpus, owner=core.identity(os.getpid()), job=job))
    for stage in ('smoke50', 's1', 'main'):
        stage_dir = directory/'jobs'/stage
        recover_stage(stage_dir)
        existing = read(stage_dir/'TERMINAL.json')
        if existing:
            if existing['status'] != 'COMPLETE':
                raise RuntimeError('Prior failed stage retained: '+str(stage_dir))
            continue
        args = ['--job', job['name'], '--stage', 's1' if stage == 'smoke50' else stage,
                '--manifest', job['manifest'], '--fsdp-devices', str(len(gpus))]
        if stage == 'smoke50':
            args += ['--smoke-steps', '50']
        result = core.run_child(stage, args, gpus, handles+[joblock])
        if result['status'] != 'COMPLETE':
            raise RuntimeError(stage+' failed; dependent stages stopped, other arms continue')
    checkpoint_event(job)
    core.state('COMPLETE', name=job['name'], host=HOST, gpus=gpus)
    core.atomic(directory/'TERMINAL.json', dict(status='COMPLETE', utc=core.utc(), host=HOST,
        checkpoint=str(SHARED/'checkpoints/pi05_aloha_full_base'/job['name']/'9000')))



def finalize_paused_main(registry):
    """Finish receipts for a prior main stage; never acquire GPUs or start work.

    Durable runners retain job/GPU locks when their CPU observer is reloaded.
    Only an EXIT from that last stage can complete this already-started arm.
    """
    finished = []
    for job in registry.get('jobs', []):
        directory = RUNTIME/'jobs'/job['name']
        if read(directory/'TERMINAL.json'):
            continue
        assigned = read(directory/'ASSIGNED.json')
        main = directory/'jobs/main'
        started = read(main/'STARTED.json')
        if assigned.get('host') != HOST or not started:
            continue
        if not read(main/'EXIT.json'):
            # Observe the durable runner only: no new lease or GPU query.
            # STEP remains the source for progress; retain the existing stage.
            if core.alive(started.get('owner', {})):
                current = read(directory/'CURRENT.json')
                if current.get('phase') == 'RUNNING_main':
                    core.atomic(directory/'CURRENT.json', dict(current, utc=core.utc(),
                        draining_existing_main=True, observer=core.identity(os.getpid()),
                        durable_owner_verified=started['owner']))
            continue
        with (directory/'job.lock').open('a') as lock:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                continue
            if read(directory/'TERMINAL.json'):
                continue
            recover_stage(main)
            states = {stage:read(directory/'jobs'/stage/'TERMINAL.json').get('status')
                      for stage in ('smoke50', 's1', 'main')}
            if any(status == 'FAILED' for status in states.values()):
                core.atomic(directory/'TERMINAL.json', dict(status='FAILED', utc=core.utc(), host=HOST,
                    recovered_while_host_paused=True, stage_states=states))
                finished.append(job['name'])
                continue
            if not all(status == 'COMPLETE' for status in states.values()):
                continue
            checkpoint = SHARED/'checkpoints/pi05_aloha_full_base'/job['name']/'9000'
            if (not all((checkpoint/part).is_file() for part in ('_CHECKPOINT_METADATA','params/_METADATA'))
                    or not (checkpoint/'assets').is_dir() or not any((checkpoint/'assets').rglob('*'))):
                core.atomic(directory/'CURRENT.json', dict(phase='WAIT_FINAL_CHECKPOINT', utc=core.utc(), host=HOST,
                    reason='main exited successfully; final params/metadata/assets not all present',
                    recovered_while_host_paused=True))
                continue
            checkpoint_event(job)
            core.atomic(directory/'CURRENT.json', dict(phase='COMPLETE', utc=core.utc(), host=HOST,
                recovered_while_host_paused=True))
            core.atomic(directory/'TERMINAL.json', dict(status='COMPLETE', utc=core.utc(), host=HOST,
                checkpoint=str(checkpoint), recovered_while_host_paused=True))
            finished.append(job['name'])
    return finished


def run(slot):
    if not HOST.startswith('dsw-'):
        raise RuntimeError('This batch trains on H20; A100 evaluation has priority')
    RUNTIME.mkdir(parents=True, exist_ok=True)
    slotdir = RUNTIME/'workers'/HOST/str(slot)
    slotdir.mkdir(parents=True, exist_ok=True)
    slotlock = (slotdir/'worker.lock').open('a')
    fcntl.flock(slotlock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    event('Coverage worker started', slot=slot, owner=core.identity(os.getpid()))
    while True:
        registry = read(HERE/'REGISTRY.json')
        if not gpu_admission.allow_new_work():
            finalized = finalize_paused_main(registry)
            core.atomic(slotdir/'CURRENT.json', dict(phase='PAUSED_NEW_ALLOCATIONS', utc=core.utc(),
                host=HOST, slot=slot, owner=core.identity(os.getpid()), finalized_existing_main=finalized))
            time.sleep(30)
            continue
        os.environ['COVERAGE_SOURCE_MAP'] = json.dumps(read(HERE/'SOURCE_MAP_H20.json'))
        ready = read(HERE/'READY_H20.json').get('jobs', {})
        retired_names = set(read(ROOT/'eval/queue_cleanup_20261111/RETIREMENTS.json').get('retired_training_names', []))
        pending = [job for job in registry.get('jobs', []) if job['name'] not in retired_names
                   and not (RUNTIME/'jobs'/job['name']/'TERMINAL.json').exists()]
        core.atomic(slotdir/'CURRENT.json', dict(phase='WAIT_READY_OR_FREE_GPU', utc=core.utc(),
            host=HOST, slot=slot, owner=core.identity(os.getpid()), pending=[j['name'] for j in pending]))
        if not pending and registry.get('jobs'):
            core.atomic(slotdir/'CURRENT.json', dict(phase='QUEUE_COMPLETE', utc=core.utc(), host=HOST, slot=slot))
            return
        ran = False
        for job in pending:
            if not ready.get(job['name'], {}).get('ready'):
                continue
            directory = RUNTIME/'jobs'/job['name']
            directory.mkdir(parents=True, exist_ok=True)
            lock = (directory/'job.lock').open('a')
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                lock.close()
                continue
            handles = []
            try:
                if (directory/'TERMINAL.json').exists():
                    continue
                assigned = read(directory/'ASSIGNED.json')
                # Once started, a run is resumed only on its original host.
                if assigned and assigned['host'] != HOST:
                    continue
                gpus, handles = claim_gpu()
                if not handles:
                    break
                core.atomic(slotdir/'CURRENT.json', dict(phase='RUNNING', utc=core.utc(),
                    host=HOST, slot=slot, job=job['name'], gpus=gpus, owner=core.identity(os.getpid())))
                ran = True
                try:
                    execute(job, gpus, handles, lock)
                except Exception:
                    error = traceback.format_exc()
                    core.atomic(directory/'TERMINAL.json', dict(status='FAILED', utc=core.utc(), host=HOST, error=error))
                    event('Arm stopped; preserved failure and continuing next approved arm', job=job['name'], error=error)
            finally:
                for handle in handles:
                    handle.close()
                lock.close()
            if ran:
                break
        if not ran:
            time.sleep(30)


def supervise(slot):
    directory = RUNTIME/'workers'/HOST/str(slot)
    directory.mkdir(parents=True, exist_ok=True)
    lock = (directory/'supervisor.lock').open('a')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    for attempt in range(4):
        log = directory/f'worker_{time.time_ns()}.log'
        with log.open('x') as out:
            child = subprocess.Popen(['/usr/bin/python3', '-u', '-B', str(Path(__file__)), '--slot', str(slot), '--run'],
                stdin=subprocess.DEVNULL, stdout=out, stderr=subprocess.STDOUT)
        while child.poll() is None:
            core.atomic(directory/'SUPERVISOR.json', dict(status='RUNNING', utc=core.utc(),
                owner=core.identity(os.getpid()), child=core.identity(child.pid), host=HOST, attempt=attempt))
            time.sleep(20)
        if child.returncode == 0:
            return
        event('Worker controller restart; trainer job and GPU locks remain inherited', slot=slot, attempt=attempt, exit_code=child.returncode)
    core.atomic(directory/'SUPERVISOR.json', dict(status='RESTART_LIMIT', utc=core.utc(), host=HOST))
    event('Controller exhausted three restarts; needs attention', slot=slot)


if __name__ == '__main__':
    sys.path.insert(0, str(ROOT/'eval/experiment_freeze_20261111'))
    from experiment_policy import training_guard
    training_guard()
    parser = argparse.ArgumentParser()
    parser.add_argument('--slot', type=int, required=True)
    parser.add_argument('--run', action='store_true')
    parser.add_argument('--supervise', action='store_true')
    args = parser.parse_args()
    if args.supervise:
        supervise(args.slot)
    elif args.run:
        run(args.slot)
    else:
        parser.error('Specify --run or --supervise')
