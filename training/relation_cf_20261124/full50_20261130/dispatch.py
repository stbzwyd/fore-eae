"""One resumable task per free A100 GPU for CORD + Rel-CF (relation_s42) full50."""
from contextlib import ExitStack
import fcntl
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
import time
import traceback

HERE = Path(__file__).resolve().parent
E = HERE.parents[2]
sys.path.insert(0, str(HERE))
import cell
sys.path.insert(0, str(E / 'eval/gpu_pool_20261104'))
import common

HOSTNAME = socket.gethostname()
NODE = common.host_key()
RUNTIME = HERE / 'runtime' / NODE
ACTIVE = {}


def locked(stack, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    handle = stack.enter_context(path.open('a'))
    fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
    return handle


def done(task):
    row = common.read(cell.OUT / task / 'SUMMARY.json')
    return row.get('status') == 'COMPLETE' and row.get('episodes') == 100 and row.get('model') == cell.ARM


def write_status(status, **more):
    active = [
        dict(task=task, gpu=gpu, pid=proc.pid, started_utc=started)
        for gpu, (task, proc, started) in sorted(ACTIVE.items())
    ]
    common.atomic(
        RUNTIME / 'STATUS.json',
        dict(status=status, host=NODE, hostname=HOSTNAME, utc=common.utc(), controller_pid=os.getpid(), active=active, **more),
    )


def try_task(gpu, tasks):
    with ExitStack() as gpu_stack:
        try:
            gpu_file = locked(gpu_stack, common.root() / 'host_gpu_locks' / HOSTNAME / f'gpu{gpu}.lock')
        except BlockingIOError:
            return
        if gpu not in common.gpu_snapshot()['idle_gpu_indices']:
            return
        for task in tasks:
            directory = cell.OUT / task
            if done(task):
                continue
            with ExitStack() as owner:
                try:
                    task_file = locked(owner, HERE / 'runtime/task_locks' / f'{task}.lock')
                except BlockingIOError:
                    continue
                if done(task):
                    continue
                descriptor = common.read(directory / 'REGISTRATION.json')
                if descriptor and descriptor.get('host') != HOSTNAME:
                    continue
                until = common.read(directory / 'RETRY.json').get('retry_after', 0)
                if time.time() < until:
                    continue
                directory.mkdir(parents=True, exist_ok=True)
                handles = (gpu_file.fileno(), task_file.fileno())
                env = dict(cell.whole.eae_launch.clean_environment(), FORE_REL_FULL50_FDS=','.join(map(str, handles)))
                argv = [str(cell.whole.eae_launch.JAX), '-Bu', str(HERE / 'cell.py'), task, str(gpu)]
                with (directory / 'launcher.log').open('a') as log:
                    proc = subprocess.Popen(
                        argv, cwd=E, env=env, stdout=log, stderr=subprocess.STDOUT,
                        stdin=subprocess.DEVNULL, pass_fds=handles, start_new_session=True,
                    )
                started = common.utc()
                ACTIVE[gpu] = (task, proc, started)
                common.atomic(
                    directory / 'RUNNING.json',
                    dict(host=HOSTNAME, node=NODE, gpu=gpu, pid=proc.pid, utc=started, command=argv, batch=cell.BATCH),
                )
                return


def collect():
    for gpu, (task, proc, started) in list(ACTIVE.items()):
        code = proc.poll()
        if code is None:
            continue
        del ACTIVE[gpu]
        if code or not done(task):
            directory = cell.OUT / task
            prior = common.read(directory / 'RETRY.json').get('technical_failures', 0)
            backoff = min(1800, 60 * 2 ** min(prior, 5))
            error = dict(
                utc=common.utc(), host=HOSTNAME, gpu=gpu, task=task, pid=proc.pid,
                returncode=code, started_utc=started, technical_failures=prior + 1,
                retry_after=time.time() + backoff,
            )
            (directory / 'attempts').mkdir(parents=True, exist_ok=True)
            common.atomic(directory / 'attempts' / f'exit_{proc.pid}_{time.time_ns()}.json', error)
            common.atomic(directory / 'RETRY.json', error)


def refresh_report_safely():
    try:
        subprocess.run([sys.executable, '-B', str(HERE / 'report.py')], cwd=HERE, timeout=60, check=False)
    except Exception:
        pass


def supervise():
    with ExitStack() as stack:
        try:
            locked(stack, RUNTIME / 'controller.lock')
        except BlockingIOError:
            return
        tasks = cell.load(cell.MANIFEST)['remaining_tasks']
        last_report = 0.0
        while True:
            collect()
            pending = [task for task in tasks if not done(task)]
            if time.monotonic() - last_report >= 60 or not pending:
                refresh_report_safely()
                last_report = time.monotonic()
            if not pending and not ACTIVE:
                write_status('COMPLETE', completed_new_tasks=len(tasks))
                return
            for gpu in common.gpu_snapshot()['idle_gpu_indices']:
                if gpu not in ACTIVE:
                    try_task(gpu, pending)
            write_status('RUNNING' if ACTIVE else 'WAITING', completed_new_tasks=len(tasks) - len(pending))
            time.sleep(12)


def start():
    with ExitStack() as stack:
        locked(stack, RUNTIME / 'start.lock')
        previous = common.read(RUNTIME / 'STARTED.json')
        if common.alive(previous.get('owner', {})):
            print(json.dumps(previous))
            return
        with (RUNTIME / 'controller.log').open('a') as log:
            proc = subprocess.Popen(
                [sys.executable, '-Bu', __file__, 'run'], cwd=HERE,
                stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT, start_new_session=True,
            )
        receipt = dict(
            utc=common.utc(), host=NODE, hostname=HOSTNAME, owner=common.identity(proc.pid),
            registration_sha256=cell.sha(cell.MANIFEST),
        )
        common.atomic(RUNTIME / 'STARTED.json', receipt)
        print(json.dumps(receipt))


if __name__ == '__main__':
    if HOSTNAME not in cell.HOSTS or not cell.MANIFEST.is_file():
        raise SystemExit('Requires a registered expansion on an approved A100')
    RUNTIME.mkdir(parents=True, exist_ok=True)
    if sys.argv[1:] == ['start']:
        start()
    elif sys.argv[1:] == ['run']:
        try:
            supervise()
        except Exception:
            write_status('ERROR', error=traceback.format_exc())
            raise
    else:
        raise SystemExit('Use start or run')
