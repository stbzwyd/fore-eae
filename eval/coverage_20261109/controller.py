"""Finite A100 queue for registered coverage models, gated by verified params."""
import argparse
import fcntl
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
import time

HERE = Path(__file__).resolve().parent
E = HERE.parents[1]
W = E / 'validation/coverage_20261109'
sys.path.insert(0, str(E / 'eval/gpu_pool_20261104'))
import common as c
import admission
sys.path.insert(0, str(HERE))
import dispatch_policy_20261110 as dispatch_policy
HOST = c.host_key()
N = W / 'nodes' / HOST
ENV_ERRORS = ('modulenotfounderror', 'importerror', 'connection reset', 'connection refused',
              'broken pipe', 'input/output error', 'cuda error', 'cuda_error', 'out of memory',
              'resource_exhausted', 'driver/library', 'failed to initialize nvml')


def checkpoint_ready(job):
    cp = Path(job['checkpoint'])
    receipt = c.read(job['verified_receipt'])
    return (receipt.get('status') == 'PARAMS_ASSETS_PROMOTED'
            and receipt.get('checkpoint') == str(cp)
            and (cp / 'params/_METADATA').is_file()
            and (cp / '_CHECKPOINT_METADATA').is_file()
            and (cp / 'assets').is_dir())


def refresh(job):
    directory = W / 'jobs' / job['name']
    terminal = c.read(directory / 'TERMINAL.json')
    if terminal:
        return terminal
    for attempt in range(4):
        run = directory / f'attempt{attempt}'
        started = c.read(run / 'STARTED.json')
        exited = c.read(run / 'EXIT.json')
        if exited:
            summary = c.read(job['summary'])
            if exited.get('returncode') == 0 and summary.get('valid_complete', summary.get('complete', False)):
                terminal = dict(status='COMPLETE', utc=c.utc(), host=started.get('host'),
                                gpu=started.get('gpu'), summary=summary, attempt=attempt)
                c.atomic(directory / 'TERMINAL.json', terminal)
                return terminal
            log = run / 'native.log'
            text = log.read_text(errors='replace')[-25000:].lower() if log.exists() else ''
            environment = exited.get('returncode') in (None, -9, -11, -15, 137) or any(x in text for x in ENV_ERRORS)
            limit = dispatch_policy.experiment_freeze.attempts_allowed(job)
            if attempt + 1 >= limit or (not environment and not dispatch_policy.experiment_freeze.active()):
                terminal = dict(status='FAILED', utc=c.utc(), host=started.get('host'),
                    attempt=attempt, exit=exited, environment_failure=environment, logs_retained=True)
                c.atomic(directory / 'TERMINAL.json', terminal)
                return terminal
            continue
        if started:
            if started.get('host') == HOST and not c.command_alive(run):
                c.atomic(run / 'EXIT.json', dict(returncode=None, utc=c.utc(), reason='Owned runner and trainer disappeared'))
            return dict(status='RUNNING', host=started.get('host'), gpu=started.get('gpu'),
                        owner=started.get('owner'), attempt=attempt, summary=c.read(job['summary']))
        external = dispatch_policy.external_assignment(job)
        if not dispatch_policy.experiment_freeze.allows(job):
            return dict(status='FROZEN_BY_USER', attempt=attempt, reason='Final experiment scope')
        if external:
            return dict(status='RESERVED_EXTERNAL', attempt=attempt, external_assignment=external)
        return dict(status='PENDING' if checkpoint_ready(job) else 'WAIT_VERIFIED_CHECKPOINT', attempt=attempt)


def original_core_needs_slot():
    """Keep its assigned A100-2 first in line; other hosts and spare cards work."""
    name = 'expandedplain_20261109_core_e1_r0'
    old = E / 'validation/p_continue_20261107'
    entry = next((j for j in c.read(old / 'MANIFEST.json').get('jobs', []) if j['name'] == name), None)
    if entry is None or HOST != entry.get('assigned_host', 'a100-2'):
        return False
    descriptor = c.read(entry['descriptor'])
    summary_path = entry.get('summary') or str(Path(descriptor['out']) / 'summary.json')
    summary = c.read(summary_path)
    if summary.get('valid_complete', summary.get('complete', False)):
        return False
    directory = old / 'jobs' / name
    return not any(c.command_alive(d) for d in directory.glob('attempt*') if d.is_dir())


def gpu_locks(gpu):
    handles = []
    roots = [E / 'validation/gpu_pool_20261104/host_gpu_locks' / socket.gethostname(),
             E / 'validation/a100_pool_20261104/locks' / socket.gethostname()]
    if HOST == 'a100-3':
        roots += [E / 'validation', E / 'validation/recovery_20261026']
    try:
        for root in roots:
            root.mkdir(parents=True, exist_ok=True)
            handle = (root / f'gpu{gpu}.lock').open('a')
            handles.append(handle)
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if gpu not in c.gpu_snapshot()['idle_gpu_indices']:
            raise BlockingIOError('GPU changed after lease acquisition')
        return handles
    except BaseException:
        for handle in handles:
            handle.close()
        raise


def free_port(base, gpu):
    for candidate in range(base, 64000, 8):
        with socket.socket() as sock:
            try:
                sock.bind(('127.0.0.1', candidate + gpu))
                return candidate
            except OSError:
                continue
    raise RuntimeError('No unused policy port found')


def launch(job, state, gpu):
    directory = W / 'jobs' / job['name']
    directory.mkdir(parents=True, exist_ok=True)
    handles = []
    try:
        claim = (directory / 'job.lock').open('a')
        handles.append(claim)
        fcntl.flock(claim, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if refresh(job)['status'] != 'PENDING':
            return False
        if not dispatch_policy.allow_new(job, HOST):
            return False
        handles += gpu_locks(gpu)
        if not dispatch_policy.allow_new(job, HOST):
            return False
        run = directory / f"attempt{state['attempt']}"
        run.mkdir(exist_ok=True)
        descriptor = c.read(job['descriptor'])
        if descriptor['coverage_group'] in ('C', 'D') and descriptor['coverage_panel'] == 'held8':
            raise RuntimeError('C/D held8 must remain locked')
        descriptor.update(port_base=free_port(descriptor['port_base'], gpu),
                          resume_existing_output=bool(state['attempt']))
        attempt_job = run / 'job.json'
        c.atomic(attempt_job, descriptor)
        command = [x.replace('{gpu}', str(gpu)) for x in job['command']]
        command[command.index('--job') + 1] = str(attempt_job)
        inherited = ','.join(str(f.fileno()) for f in handles)
        env = dict(os.environ, OMP_NUM_THREADS='8', OPENBLAS_NUM_THREADS='1',
                   PYTHONDONTWRITEBYTECODE='1', CRAFT_LOCK_FDS=inherited, SCALE_EVAL_LOCK_FDS=inherited)
        runner = ['/usr/bin/python3', '-B', str(E / 'training/scaleup_20261104/train_runner.py'),
                  '--directory', str(run), '--', *command]
        with (run / 'native.log').open('a') as log:
            child = subprocess.Popen(runner, env=env, cwd=E, stdin=subprocess.DEVNULL,
                stdout=log, stderr=subprocess.STDOUT, pass_fds=tuple(f.fileno() for f in handles), start_new_session=True)
        c.atomic(run / 'STARTED.json', dict(owner=c.identity(child.pid), host=HOST,
                                          gpu=gpu, utc=c.utc(), command=command))
        return True
    except BlockingIOError:
        return False
    finally:
        for handle in handles:
            handle.close()


def run():
    if HOST not in ('a100-1', 'a100-2', 'a100-3'):
        raise ValueError('Coverage comparisons run on A100 only')
    N.mkdir(parents=True, exist_ok=True)
    with (N / 'queue.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        jobs = c.read(W / ('ACTIVE_MANIFEST.json' if (W / 'ACTIVE_MANIFEST.json').exists() else 'MANIFEST.json'))['jobs']
        while True:
            states = {job['name']: refresh(job) for job in jobs}
            pending = [job for job in jobs if states[job['name']]['status'] == 'PENDING']
            free = c.gpu_snapshot()['idle_gpu_indices'] if pending and admission.allow_new_work() else []
            reserve = original_core_needs_slot()
            if reserve and free:
                free = free[1:]
            for job in sorted(pending, key=dispatch_policy.sort_key):
                if not free:
                    break
                if launch(job, states[job['name']], free[0]):
                    free.pop(0)
            c.atomic(N / 'CURRENT.json', dict(utc=c.utc(), host=HOST, owner=c.identity(os.getpid()),
                phase='RUNNING_OR_WAITING', jobs=states, expanded_plain_core_slot_reserved=reserve))
            if all(s['status'] in ('COMPLETE', 'FAILED') for s in states.values()):
                c.atomic(N / 'ALL_TERMINAL.json', dict(utc=c.utc(), jobs=states))
                return
            time.sleep(20)


def supervise():
    N.mkdir(parents=True, exist_ok=True)
    with (N / 'supervisor.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        for attempt in range(4):
            with (N / f'controller_{time.time_ns()}.log').open('x') as log:
                child = subprocess.Popen(['/usr/bin/python3', '-B', '-u', str(Path(__file__)), '--run'],
                    stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
            born = time.time()
            while child.poll() is None:
                current = N / 'CURRENT.json'
                updated = current.stat().st_mtime if current.exists() else born
                if time.time() - max(born, updated) > 1200:
                    child.terminate()
                    try:
                        child.wait(timeout=10)
                    except subprocess.TimeoutExpired:
                        child.kill()
                        child.wait()
                    break
                c.atomic(N / 'WATCH.json', dict(utc=c.utc(), pid=child.pid, restart=attempt))
                time.sleep(20)
            if child.returncode == 0:
                return
        c.atomic(N / 'NEEDS_ATTENTION.json', dict(utc=c.utc(), status='QUEUE_STOPPED',
                 reason='Three environment/controller recovery attempts exhausted; GPU workers retained'))


if __name__ == '__main__':
    sys.path.insert(0,str(E/'eval/queue_cleanup_20261111'))
    from retirement_policy import guard as retirement_guard
    retirement_guard('coverage')
    p = argparse.ArgumentParser()
    p.add_argument('--run', action='store_true')
    p.add_argument('--supervise', action='store_true')
    args = p.parse_args()
    supervise() if args.supervise else run()
