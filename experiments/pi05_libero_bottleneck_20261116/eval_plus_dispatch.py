"""Run the frozen LIBERO-Plus panel on A100-3, bottleneck before official."""
import fcntl
import hashlib
import json
import os
import signal
import socket
import subprocess
import sys
import time
from datetime import datetime, timedelta, timezone
from multiprocessing import Pipe

from eval_after_train import FINAL, MODELS, SIM_PYTHON, checkpoint, policy_config, simulator_environment
from finite_chain import HERE, PYTHON, acquire, read


OUT = HERE / 'eval_plus'
EXPECTED = 10030


def now():
    return datetime.now(timezone.utc)


def atomic(path, data):
    temp = path.with_name(f'.{path.name}.{os.getpid()}.tmp')
    temp.write_text(json.dumps(data, indent=2) + '\n')
    temp.replace(path)


def wait_panel():
    ready = OUT / 'PANEL_READY.json'
    while not ready.is_file():
        if (OUT / 'PANEL_ERROR.json').is_file():
            raise RuntimeError('Panel preparation failed: see PANEL_ERROR.json')
        status('WAIT_PANEL')
        time.sleep(5)
    payload = (OUT / 'scenes.json').read_bytes()
    receipt = read(ready)
    rows = json.loads(payload)
    if (receipt.get('status') != 'READY' or len(rows) != EXPECTED or receipt.get('count') != EXPECTED
            or hashlib.sha256(payload).hexdigest() != receipt.get('scenes_sha256')):
        raise ValueError('Plus manifest does not match its frozen panel receipt')
    keys = {(row['suite'], int(row['task_index'])) for row in rows}
    if len(keys) != EXPECTED:
        raise ValueError('Plus manifest contains repeated task IDs')
    return keys


class Counts:
    """Read each atomically published result once, including pre-existing results."""
    def __init__(self, keys):
        self.keys = keys
        self.suites = sorted({suite for suite, _ in keys})
        self.rows = {model: {} for model in MODELS}

    def refresh(self, model):
        rows = self.rows[model]
        for suite in self.suites:
            directory = OUT / model / suite
            if not directory.exists():
                continue
            for name in os.listdir(directory):
                stem, ext = os.path.splitext(name)
                if ext != '.json' or not stem.isdecimal():
                    continue
                key = (suite, int(stem))
                if key in rows:
                    continue
                data = read(directory / name)
                if (key not in self.keys or data.get('model') != model
                        or (data.get('suite'), data.get('task_index')) != key
                        or type(data.get('success')) is not bool):
                    raise ValueError(f'Unexpected result {directory / name}')
                rows[key] = data['success']


def status(stage, model=None, counts=None, workers=None, **extra):
    rows = counts.rows if counts else {name: {} for name in MODELS}
    data = dict(status=stage, model=model, utc=now().isoformat(), controller_pid=os.getpid(),
                host=socket.gethostname(), dispatch_order=list(MODELS), planned_per_model=EXPECTED,
                completed={name: len(row) for name, row in rows.items()},
                successes={name: sum(row.values()) for name, row in rows.items()},
                worker_pids={gpu: proc.pid for gpu, proc in (workers or {}).items() if proc.poll() is None},
                **extra)
    atomic(OUT / 'STATUS.json', data)


def worker(model, gpu):
    import launch
    from openpi.policies.policy_config import create_trained_policy
    from openpi_client import msgpack_numpy
    from eval_plus_rollout import plus_environment

    policy = create_trained_policy(policy_config(model), checkpoint(model))
    env = plus_environment(simulator_environment(gpu))
    parent, child = Pipe(duplex=True)
    try:
        sim = subprocess.Popen([str(SIM_PYTHON), '-Bu', str(HERE / 'eval_plus_rollout.py'),
                                model, str(gpu), str(child.fileno())],
                               env=env, cwd=HERE, pass_fds=(child.fileno(),))
    finally:
        child.close()
    print(f'Policy ready, sim PID {sim.pid}, {model} GPU {gpu}', flush=True)
    try:
        while True:
            try:
                payload = parent.recv_bytes()
            except EOFError:
                break
            request = msgpack_numpy.unpackb(payload)
            actions = policy.infer(request['observation'], noise=request['noise'])['actions']
            parent.send_bytes(msgpack_numpy.packb(actions))
    except BaseException:
        if sim.poll() is None:
            sim.terminate()
        raise
    finally:
        parent.close()
        sim.wait()
    if sim.returncode:
        raise RuntimeError(f'Plus simulator returned {sim.returncode}')


def stop_owned(workers):
    live = [proc for proc in workers.values() if proc.poll() is None]
    for proc in live:
        try:
            os.killpg(proc.pid, signal.SIGTERM)
        except ProcessLookupError:
            pass
    for proc in live:
        try:
            proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            os.killpg(proc.pid, signal.SIGKILL)
            proc.wait()


def evaluate(model, handles, counts):
    from eval_plus_scores import write
    counts.refresh(model)
    start_count = len(counts.rows[model])
    if start_count == EXPECTED:
        write()
        return
    workers = {}
    began = now()
    try:
        for gpu in range(8):
            env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu), XLA_PYTHON_CLIENT_MEM_FRACTION='.65',
                       OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='1',
                       TOKENIZERS_PARALLELISM='false', WANDB_MODE='disabled')
            env.pop('JAX_PLATFORMS', None)
            with (OUT / f'{model}_gpu{gpu}.log').open('a') as log:
                workers[gpu] = subprocess.Popen([PYTHON, '-Bu', __file__, model, str(gpu)],
                        env=env, cwd=HERE, stdin=subprocess.DEVNULL, stdout=log,
                        stderr=subprocess.STDOUT, start_new_session=True,
                        pass_fds=tuple(f.fileno() for f in handles))
        while True:
            counts.refresh(model)
            failed = {gpu: p.returncode for gpu, p in workers.items() if p.poll() not in (None, 0)}
            if failed:
                raise RuntimeError(f'{model} shard exit(s) {failed}. See {model}_gpu<N>.log')
            completed = len(counts.rows[model])
            new = completed-start_count
            elapsed = (now()-began).total_seconds()
            eta = None
            if new >= 16 and elapsed > 0:
                eta = (now() + timedelta(seconds=(EXPECTED-completed)*elapsed/new)).isoformat()
            status('RUNNING' if new else 'STARTING_WORKERS', model, counts, workers,
                   stage_started_utc=began.isoformat(), stage_eta_utc=eta,
                   stage_new_results=new, stage_rate_per_hour=(round(new*3600/elapsed,2) if elapsed else None))
            if all(p.poll() is not None for p in workers.values()):
                break
            time.sleep(10)
        counts.refresh(model)
        if len(counts.rows[model]) != EXPECTED:
            raise RuntimeError(f'{model}: {len(counts.rows[model])}/{EXPECTED} complete after last worker')
        write()
    finally:
        stop_owned(workers)


def watch():
    if socket.gethostname() != 'deepx-a100-40g-3':
        raise RuntimeError('This dispatch is registered on A100-3')
    OUT.mkdir(exist_ok=True)
    with (OUT / 'controller.lock').open('a') as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            print('Plus controller already running')
            return
        handles, counts, model = [], None, None
        try:
            counts = Counts(wait_panel())
            for model in MODELS:
                counts.refresh(model)
                for item in ('params/_METADATA','assets/physical-intelligence/libero/norm_stats.json'):
                    if not (checkpoint(model) / item).is_file():
                        raise FileNotFoundError(checkpoint(model) / item)
            if read(HERE/'train30000_EXIT.json').get('returncode') != 0 or not (FINAL/'_CHECKPOINT_METADATA').is_file():
                raise RuntimeError('Missing successful 30000-step model handoff')
            model = None
            while not all((HERE / script).is_file() for script in ('eval_plus_scores.py','eval_plus_rollout.py')):
                status('WAIT_WORKER_CODE', counts=counts)
                time.sleep(3)
            if any(len(rows) < EXPECTED for rows in counts.rows.values()):
                while not handles:
                    handles = acquire()
                    if not handles:
                        status('WAIT_EIGHT_FREE_A100', counts=counts)
                        time.sleep(15)
            for model in MODELS:
                evaluate(model, handles, counts)
            status('COMPLETE', counts=counts)
        except BaseException as exc:
            status('FAILED', model, counts, error=f'{type(exc).__name__}: {exc}')
            raise
        finally:
            for handle in handles:
                handle.close()


if __name__ == '__main__':
    if sys.argv[1:] == ['watch']:
        watch()
    elif len(sys.argv) == 3 and sys.argv[1] in MODELS and int(sys.argv[2]) in range(8):
        worker(sys.argv[1], int(sys.argv[2]))
    else:
        raise SystemExit('Use watch or {bottleneck,official} <GPU/shard 0–7>')
