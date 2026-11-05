"""Backfill authorized idle A100-1/2 cards with one frozen CF chunk at a time.

No memory reservation processes, no new research jobs, no preemption. The
collector owns the final per-host GPU lock and shared chunk lock. A100-3 keeps
its existing eight-card training/data scheduler.
"""
import argparse
import datetime
import fcntl
import hashlib
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

import common as c
import admission

COLLECTOR = c.E/'training/scaleup_20261104/collect_cf_multihost.py'
RUNNER = c.E/'training/scaleup_20261104/train_runner.py'
MANIFEST = c.E/'training/scaleup_20261104/DATA_MANIFEST.json'
POLL = 15
RECOVERY = c.E/'training/scaleup_20261104/CF_RECOVERY_ACTIVE.json'


def collection_manifest():
    active = c.read(RECOVERY)
    path = Path(active.get('manifest', c.E/'validation/scaleup_20261104/TRAIN_DATA_MANIFEST.json'))
    return path, hashlib.sha256(path.read_bytes()).hexdigest()


def state(phase, **kwargs):
    c.atomic(c.runtime()/'CURRENT.json', dict(phase=phase, utc=c.utc(), owner=c.identity(os.getpid()), **kwargs))


def active_jobs():
    active = {}
    for path in (c.runtime()/'jobs').glob('*/STARTED.json'):
        start = c.read(path)
        if c.command_alive(path.parent):
            active[start['gpu']] = dict(directory=str(path.parent), **start)
        elif not (path.parent/'TERMINAL.json').exists():
            exit_record = c.read(path.parent/'EXIT.json')
            receipt = c.read(path.parent/'COLLECTOR.json')
            c.atomic(path.parent/'TERMINAL.json', dict(utc=c.utc(), status=(
                'COMPLETE' if exit_record.get('returncode') == 0 else 'FAILED'),
                exit=exit_record, collector=receipt, original_attempt_retained=True))
    return active


def launch(gpu, manifest_path):
    if not admission.allow_new_work():
        return None
    directory = c.runtime()/'jobs'/f'cf_gpu{gpu}_{time.time_ns()}'
    directory.mkdir(parents=True)
    command = ['/usr/bin/python3', '-u', '-B', str(COLLECTOR), '--gpus', str(gpu),
               '--one-chunk', '--execute', '--manifest', str(manifest_path),
               '--receipt', str(directory/'COLLECTOR.json')]
    runner = ['/usr/bin/python3', '-u', '-B', str(RUNNER), '--directory', str(directory), '--', *command]
    env = dict(os.environ, OMP_NUM_THREADS='8', OPENBLAS_NUM_THREADS='1', PYTHONDONTWRITEBYTECODE='1')
    env.pop('CUDA_VISIBLE_DEVICES', None)
    log = directory/'command.log'
    with log.open('x') as stream:
        process = subprocess.Popen(runner, cwd=c.E, env=env, stdin=subprocess.DEVNULL,
            stdout=stream, stderr=subprocess.STDOUT, start_new_session=True)
    c.atomic(directory/'STARTED.json', dict(owner=c.identity(process.pid), gpu=gpu,
        command=command, log=str(log), utc=c.utc(), host_key=c.host_key()))
    return process


def run():
    if c.host_key() not in {'a100-1', 'a100-2'}:
        raise RuntimeError('This adapter only backfills A100-1/2; A100-3 remains managed by its active pipeline')
    runtime = c.runtime(); runtime.mkdir(parents=True, exist_ok=True)
    with (runtime/'node.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        idle_since = {}; cooldown = {}; processes = {}; closed = set()
        while True:
            collection_path, collection_sha = collection_manifest()
            for gpu, process in list(processes.items()):
                if process.poll() is not None:
                    processes.pop(gpu); cooldown[gpu] = time.monotonic()+60
            jobs = active_jobs()
            # A recovered controller also gives a failed/no-work attempt a
            # bounded quiet period instead of launching repeated empty jobs.
            for path in (runtime/'jobs').glob('*/TERMINAL.json'):
                if str(path) not in closed:
                    closed.add(str(path))
                    start = c.read(path.parent/'STARTED.json')
                    receipt = c.read(path.parent/'COLLECTOR.json')
                    if receipt.get('global_complete') and receipt.get('manifest_sha256') == collection_sha:
                        c.atomic(runtime/'CF_COMPLETE.json', dict(utc=c.utc(), source=str(path.parent/'COLLECTOR.json'),
                                  manifest_sha256=collection_sha))
                    if start.get('gpu') is not None:
                        cooldown[start['gpu']] = max(cooldown.get(start['gpu'], 0), time.monotonic()+60)
            snapshot = c.gpu_snapshot(); c.atomic(runtime/'GPU.json', snapshot)
            manifest = c.read(MANIFEST)
            ready = c.read(Path(manifest['cf_demos'])/'DATA_READY.json')
            collection = c.read(Path(c.read(collection_path)['results_path'])/'COLLECTION_STATUS.json')
            complete = ready.get('status') == 'READY' or (
                c.read(runtime/'CF_COMPLETE.json').get('manifest_sha256') == collection_sha)
            window = admission.decision()
            if (runtime/'PAUSE.json').exists():
                phase = 'PAUSED_NEW_ALLOCATIONS'
            elif complete:
                phase = 'IDLE_APPROVED_CF_COMPLETE'
            elif collection.get('status') == 'TECHNICAL_FAILURES':
                phase = 'NEEDS_CF_ENVIRONMENT_REPAIR'
            elif not window['allowed']:
                phase = 'RUNNING_CF' if jobs else 'WAIT_NIGHT_WINDOW'
            elif not COLLECTOR.exists():
                phase = 'WAIT_ADAPTER_DEPLOYMENT'
            else:
                phase = 'RUNNING_CF' if jobs else 'WAIT_IDLE_GPU'
                for card in snapshot['cards']:
                    gpu = card['index']
                    if not card['idle'] or gpu in jobs:
                        idle_since.pop(gpu, None); continue
                    idle_since.setdefault(gpu, time.monotonic())
                    if time.monotonic()-idle_since[gpu] < POLL or time.monotonic() < cooldown.get(gpu, 0):
                        continue
                    # Collector obtains its lock and checks NVML again. This
                    # preliminary observation never grants permission to share.
                    process = launch(gpu, collection_path)
                    if process is None:
                        break
                    processes[gpu] = process
                    cooldown[gpu] = time.monotonic()+60
                    idle_since.pop(gpu, None)
            state(phase, gpu=snapshot, active_jobs=jobs, admission=window,
                  collection_manifest=str(collection_path), collection_manifest_sha256=collection_sha,
                  next_poll_seconds=POLL, pending_task='authorized scaleup fixed CF chunks',
                  no_dummy_gpu_reservations=True)
            time.sleep(POLL)


def supervise():
    runtime = c.runtime(); runtime.mkdir(parents=True, exist_ok=True)
    with (runtime/'supervisor.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        count = 0
        while True:
            previous = c.read(runtime/'CONTROLLER.json')
            child = None
            if c.alive(previous.get('owner', {})):
                who = previous['owner']; born = time.time()
            else:
                log = runtime/f'node_{time.time_ns()}.log'
                with log.open('x') as stream:
                    child = subprocess.Popen([sys.executable, '-u', '-B', str(Path(__file__)), '--run'],
                        cwd=c.E, stdin=subprocess.DEVNULL, stdout=stream, stderr=subprocess.STDOUT, start_new_session=True)
                who = c.identity(child.pid); born = time.time()
                c.atomic(runtime/'CONTROLLER.json', dict(owner=who, utc=c.utc(), log=str(log)))
            while c.alive(who):
                if child is not None and child.poll() is not None: break
                current = c.read(runtime/'CURRENT.json')
                c.atomic(runtime/'SUPERVISOR.json', dict(status='RUNNING', utc=c.utc(),
                    owner=c.identity(os.getpid()), child=who, restart_count=count))
                last = datetime.datetime.fromisoformat(current.get('utc', c.utc())).timestamp()
                if time.time()-max(last, born) > 1200:
                    # CPU controller only; durable collector and SIM children
                    # retain their locks and are adopted by the replacement.
                    if c.alive(who): os.kill(who['pid'], signal.SIGTERM)
                    break
                time.sleep(POLL)
            if child is not None:
                try: child.wait(timeout=30)
                except subprocess.TimeoutExpired:
                    c.atomic(runtime/'SUPERVISOR.json', dict(status='NEEDS_ATTENTION', utc=c.utc(),
                        reason='CPU controller did not exit; existing worker processes retained'))
                    return
            count += 1
            time.sleep(min(300, 15*2**min(count, 4)))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(); parser.add_argument('--run', action='store_true')
    parser.add_argument('--supervise', action='store_true'); args = parser.parse_args()
    if args.supervise: supervise()
    elif args.run: run()
    else:
        print('PLAN: A100-1/2 only; real idle cards -> one frozen CF chunk; existing A100-3 pipeline unchanged')
