"""Dispatch the registered execute25 judgment once across the three A100 nodes."""
from contextlib import ExitStack
import argparse
import fcntl
import json
import os
from pathlib import Path
import re
import socket
import subprocess
import sys
import time
import traceback

HERE = Path(__file__).resolve().parent
E = HERE.parents[1]
sys.path.insert(0, str(E / 'eval/gpu_pool_20261104'))
sys.path.insert(0, str(E / 'eval'))
import common
from eae_launch import clean_environment

EXAM = HERE / 'exam.py'
OUT = E / 'validation/adaptive_horizon_judgment_20261124'
DISPATCH = OUT / 'dispatch'
HOSTNAME = socket.gethostname()
NODE = common.host_key()
LOCAL = DISPATCH / NODE


def lock(stack, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    handle = stack.enter_context(path.open('a'))
    fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
    return handle


def report_ready():
    report = common.read(OUT / 'REPORT.json')
    return (report.get('complete') is True and report.get('status') == 'COMPLETE'
            and report.get('episodes') == report.get('expected') == 1200)


def jobs():
    result = subprocess.check_output([sys.executable, '-B', str(EXAM), 'jobs'],
                                     text=True, cwd=E, env=clean_environment())
    selected = json.loads(result)
    if (not isinstance(selected, list) or len(selected) > 60 or len(set(selected)) != len(selected)
            or not all(isinstance(job, str) and re.fullmatch(r'[A-Za-z0-9_-]+', job) for job in selected)):
        raise ValueError(f'Invalid execute25 shard manifest: {selected}')
    return selected


def done(job):
    record = common.read(OUT / 'jobs' / job / 'DONE.json')
    return record.get('complete') is True and record.get('job_id') == job


def state(active, phase, **extra):
    common.atomic(LOCAL / 'STATUS.json', dict(host=HOSTNAME, utc=common.utc(),
                  active=[dict(job=job, gpu=gpu, pid=proc.pid)
                          for gpu, (job, proc) in sorted(active.items())],
                  controller=common.identity(os.getpid()), phase=phase, **extra))


def launch(gpu, pending, active):
    with ExitStack() as gpu_hold:
        try:
            gpu_lock = lock(gpu_hold, common.root() / 'host_gpu_locks' / HOSTNAME / f'gpu{gpu}.lock')
        except BlockingIOError:
            return
        if gpu not in common.gpu_snapshot()['idle_gpu_indices']:
            return
        for job in pending:
            directory = DISPATCH / 'shards' / job
            with ExitStack() as job_hold:
                try:
                    job_lock = lock(job_hold, directory / 'lease.lock')
                except BlockingIOError:
                    continue
                if done(job) or time.time() < common.read(directory / 'RETRY.json').get('after', 0):
                    continue
                fds = (gpu_lock.fileno(), job_lock.fileno())
                argv = [sys.executable, '-Bu', str(EXAM), 'run', job, '--gpu', str(gpu)]
                env = dict(clean_environment(), CRAFT_LOCK_FDS=','.join(map(str, fds)))
                with (directory / 'launcher.log').open('a') as log:
                    proc = subprocess.Popen(argv, env=env, cwd=E, pass_fds=fds,
                                            start_new_session=True, stdin=subprocess.DEVNULL,
                                            stdout=log, stderr=subprocess.STDOUT)
                active[gpu] = job, proc
                common.atomic(directory / 'RUNNING.json', dict(utc=common.utc(), host=HOSTNAME,
                              gpu=gpu, process=common.identity(proc.pid), command=argv))
                return


def collect(active):
    for gpu, (job, proc) in list(active.items()):
        rc = proc.poll()
        if rc is None:
            continue
        del active[gpu]
        if rc or not done(job):
            directory = DISPATCH / 'shards' / job
            count = common.read(directory / 'RETRY.json').get('failures', 0) + 1
            failure = dict(job=job, host=HOSTNAME, gpu=gpu, pid=proc.pid, exit=rc, utc=common.utc(),
                           failures=count, after=time.time() + min(900, 60 * 2 ** min(count - 1, 4)))
            common.atomic(directory / 'attempts' / f'{time.time_ns()}.json', failure)
            common.atomic(directory / 'RETRY.json', failure)


def supervise():
    active = {}
    with ExitStack() as session:
        try:
            lock(session, LOCAL / 'controller.lock')
        except BlockingIOError:
            return
        selected = jobs()
        while not report_ready():
            collect(active)
            pending = [job for job in selected if not done(job)]
            if not pending and not active:
                with ExitStack() as finish:
                    try:
                        lock(finish, DISPATCH / 'report.lock')
                    except BlockingIOError:
                        time.sleep(10)
                        continue
                    if not report_ready():
                        subprocess.run([sys.executable, '-Bu', str(EXAM), 'report'],
                                       check=True, env=clean_environment(), cwd=E)
                        if not report_ready():
                            raise RuntimeError('report command finished without a complete 1200-episode REPORT')
                break
            snapshot = common.gpu_snapshot()
            for gpu in snapshot['idle_gpu_indices']:
                if gpu not in active:
                    launch(gpu, pending, active)
            state(active, 'RUNNING' if active else 'WAITING', pending_global=len(pending))
            time.sleep(10)
        state(active, 'COMPLETE')


def start():
    with ExitStack() as start_lock:
        lock(start_lock, LOCAL / 'start.lock')
        previous = common.read(LOCAL / 'STARTED.json')
        if report_ready() or common.alive(previous.get('controller', {})):
            print(json.dumps(previous or dict(phase='COMPLETE', report=str(OUT / 'REPORT.json'))))
            return
        with (LOCAL / 'controller.log').open('a') as log:
            proc = subprocess.Popen([sys.executable, '-Bu', str(Path(__file__).resolve()), 'run'],
                                    cwd=E, env=clean_environment(), start_new_session=True,
                                    stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT)
        receipt = dict(utc=common.utc(), host=HOSTNAME, controller=common.identity(proc.pid))
        common.atomic(LOCAL / 'STARTED.json', receipt)
        print(json.dumps(receipt))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command', choices=['run', 'start', 'status'])
    command = parser.parse_args().command
    if NODE not in ('a100-1', 'a100-2', 'a100-3'):
        raise SystemExit('This batch is registered for A100-1/2/3.')
    if command == 'status':
        print(json.dumps(common.read(LOCAL / 'STATUS.json')))
    elif command == 'start':
        start()
    else:
        try:
            supervise()
        except Exception:
            common.atomic(LOCAL / 'ERROR.json', dict(utc=common.utc(), error=traceback.format_exc()))
            raise
