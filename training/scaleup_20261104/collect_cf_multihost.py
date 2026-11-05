"""Shared, finite CF chunks across the three A100 hosts; default is a CPU plan.

The unchanged collector still runs the expert. This wrapper only claims fixed
chunks, isolates host caches, and passes claim/GPU locks to the real worker.
"""
from __future__ import annotations

import argparse
import concurrent.futures
import contextlib
import datetime
import fcntl
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
import threading
import time
import traceback
import types

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT/'eval/gpu_pool_20261104'))
import admission
DEFAULT = ROOT / 'validation/scaleup_20261104/TRAIN_DATA_MANIFEST.json'
HOSTS = {'deepx-a100-40g-1', 'deepx-a100-40g-2', 'deepx-a100-40g-3'}
PRIMARY = 'deepx-a100-40g-3'
CHUNK_SCENES = 5  # A single partition across every host; never change per worker.
MAX_ATTEMPTS = 4  # One initial attempt plus three environment retries, globally.
ENV_ERRORS = ('modulenotfounderror', 'importerror', 'connection reset', 'connection refused',
              'broken pipe', 'no space left', 'input/output error', 'resource temporarily unavailable',
              'cuda_error', 'cuda error', 'driver/library', 'out of memory', 'resource_exhausted',
              'failed to initialize nvml', 'no nvidia')


def load_collector():
    spec = importlib.util.spec_from_file_location('shared_cf_original', HERE/'collect_cf.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


cf = load_collector()


def utc():
    return datetime.datetime.now(datetime.timezone.utc).isoformat()


def read(path):
    path = Path(path)
    return json.loads(path.read_text()) if path.exists() else {}


def atomic(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f'{path.name}.{os.getpid()}.{threading.get_ident()}.tmp')
    tmp.write_text(json.dumps(value, indent=2)+'\n')
    tmp.replace(path)


def identity(pid=None):
    pid = os.getpid() if pid is None else pid
    return dict(hostname=socket.gethostname(), pid=pid,
                start_ticks=int(Path(f'/proc/{pid}/stat').read_text().rsplit(')', 1)[1].split()[19]))


def chunk_key(task, episodes):
    return task + '__' + '_'.join(map(str, episodes))


def gpu_lock_path(host, gpu):
    if host == PRIMARY:
        return ROOT/'validation/recovery_20261026'/f'gpu{gpu}.lock'
    return ROOT/'validation/a100_pool_20261104/locks'/host/f'gpu{gpu}.lock'


def inherited_lock_fds():
    result = {}
    for token in os.environ.get('CRAFT_LOCK_FDS', '').split(','):
        if token:
            fd = int(token)
            result[Path(os.readlink(f'/proc/self/fd/{fd}')).resolve()] = fd
    return result


def gpu_idle(gpu):
    rows = subprocess.check_output(['nvidia-smi', '--query-gpu=index,uuid,memory.used',
                                    '--format=csv,noheader,nounits'], text=True, timeout=20)
    cards = {int(r.split(',')[0]): [v.strip() for v in r.split(',')]
             for r in rows.splitlines() if r.strip()}
    apps = subprocess.check_output(['nvidia-smi', '--query-compute-apps=gpu_uuid,pid',
                                    '--format=csv,noheader,nounits'], text=True, timeout=20)
    busy = {r.split(',')[0].strip() for r in apps.splitlines() if r.strip()}
    return gpu in cards and cards[gpu][1] not in busy and int(cards[gpu][2]) <= 256


def acquire_gpu(host, gpu, inherited, idle_check=gpu_idle):
    """A prior node lease is reused; a fresh lease additionally checks occupancy."""
    path = gpu_lock_path(host, gpu).resolve()
    if path in inherited:
        handle = os.fdopen(os.dup(inherited[path]), 'a')
        try:
            if os.fstat(handle.fileno()).st_ino != path.stat().st_ino:
                raise RuntimeError('Inherited GPU lock inode changed')
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
            if host != PRIMARY and not idle_check(gpu):
                handle.close()
                return None
            return handle
        except BaseException:
            handle.close()
            raise
    if not admission.allow_new_work():
        return None
    if host == PRIMARY:
        raise RuntimeError('A100-3 CF joins through queue_data_multihost with its existing 8 GPU leases')
    path.parent.mkdir(parents=True, exist_ok=True)
    handle = path.open('a')
    try:
        fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if not admission.allow_new_work() or not idle_check(gpu):
            handle.close()
            return None
        return handle
    except BlockingIOError:
        handle.close()
        return None
    except BaseException:
        handle.close()
        raise


class Campaign:
    def __init__(self, manifest_path):
        self.manifest_path = Path(manifest_path).resolve()
        raw = self.manifest_path.read_bytes()
        self.manifest = json.loads(raw)
        self.digest = hashlib.sha256(raw).hexdigest()
        assert self.manifest['protocol'] == 'private_cf_fixed_attempts_v1'
        scenes = self.manifest['scene_attempts']
        assert all(s['seed'] >= 200000 for s in scenes)
        assert len({(s['task'], s['seed']) for s in scenes}) == len(scenes)
        self.output = Path(self.manifest['results_path'])
        self.pool = self.output/'multihost'
        self.batches = cf.fixed_batches(self.manifest, self.manifest['tasks'], CHUNK_SCENES)
        self.scene_map = {(s['task'], s['episode']): s for s in scenes}

    def prepare(self):
        self.pool.mkdir(parents=True, exist_ok=True)
        with (self.pool/'REGISTRY.lock').open('a') as handle:
            fcntl.flock(handle, fcntl.LOCK_EX)
            path = self.pool/'REGISTRY.json'
            expected = dict(manifest_sha256=self.digest, chunk_scenes=CHUNK_SCENES,
                            manifest=str(self.manifest_path), output=str(self.output))
            if path.exists():
                if read(path) != expected:
                    raise RuntimeError('Shared output is already registered to a different frozen manifest/partition')
            else:
                atomic(path, expected)

    def scenes(self, task, episodes):
        return [self.scene_map[(task, ep)] for ep in episodes]

    def finished(self, task, episodes):
        return all(cf.terminal(self.output, s) for s in self.scenes(task, episodes))

    def claim_path(self, task, episodes):
        return self.pool/'chunks'/chunk_key(task, episodes)

    def claim(self, task, episodes):
        """Lock is never deleted or stolen on heartbeat age. Worker inherits it."""
        path = self.claim_path(task, episodes)
        path.mkdir(parents=True, exist_ok=True)
        handle = (path/'claim.lock').open('a')
        try:
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
            if self.finished(task, episodes):
                handle.close()
                return None
            return handle
        except BlockingIOError:
            handle.close()
            return None

    def attempt_slots(self, task, episodes):
        directory = self.claim_path(task, episodes)
        attempts = sorted(directory.glob('attempt[0-9][0-9]'))
        if attempts:
            last = read(attempts[-1]/'FINISHED.json')
            if last and last.get('status') != 'complete' and not last.get('environment_failure'):
                return 0
        return max(0, MAX_ATTEMPTS-len(attempts))

    def counts(self):
        scenes = self.manifest['scene_attempts']
        done = sum(cf.terminal(self.output, s) for s in scenes)
        errors = sum((self.output/s['task']/f"episode{s['episode']:03d}"/'execution_error.json').exists()
                     for s in scenes)
        valid = sum((self.output/s['task']/f"episode{s['episode']:03d}"/'result.json').exists()
                    for s in scenes)
        return dict(expected=len(scenes), terminal=done, remaining=len(scenes)-done,
                    valid_scene_results=valid, technical_errors=errors)

    def publish_complete(self):
        """A partial host must never replace the global receipt with success."""
        counts = self.counts()
        if counts['remaining']:
            return False
        with (self.pool/'SUMMARY.lock').open('a') as handle:
            fcntl.flock(handle, fcntl.LOCK_EX)
            prior = self.output/'COLLECTION_STATUS.json'
            if prior.exists() and read(prior).get('complete') is True and not counts['technical_errors']:
                return True
            if prior.exists():
                archive = self.pool/f'previous_collection_status_{time.time_ns()}.json'
                archive.write_bytes(prior.read_bytes())
            rows = []
            for task in self.manifest['tasks']:
                selected = [s for s in self.manifest['scene_attempts'] if s['task'] == task]
                errors = sum((self.output/task/f"episode{s['episode']:03d}"/'execution_error.json').exists()
                             for s in selected)
                rows.append(dict(task=task, status='complete', expected=len(selected), scene_errors=errors))
            complete = not counts['technical_errors']
            atomic(prior, dict(campaign=self.manifest['campaign'], complete=complete,
                               status='COMPLETE' if complete else 'TECHNICAL_FAILURES',
                               tasks=rows, **counts, multihost=True, manifest_sha256=self.digest,
                               worker_records=str(self.pool/'runs'), completed_utc=utc()))
        return complete


class Limit:
    def __init__(self, maximum):
        self.maximum = maximum
        self.started = 0
        self.lock = threading.Lock()

    def full(self):
        with self.lock:
            return self.maximum is not None and self.started >= self.maximum

    def take(self):
        with self.lock:
            if self.maximum is not None and self.started >= self.maximum:
                return False
            self.started += 1
            return True


class OriginalRunner:
    """Thread-local additions to the unchanged collector's Popen and lane paths."""
    def __init__(self, host):
        self.host = host
        self.context = threading.local()
        self.original_paths = cf.lane_paths
        cf.lane_paths = self.paths
        # Replace only this imported module's reference, not subprocess globally.
        cf.subprocess = types.SimpleNamespace(Popen=self.popen, STDOUT=subprocess.STDOUT)

    def paths(self, output, gpu, lane, task, episodes):
        attempt = self.context.attempt
        return (attempt/'scratch', output/'multihost/cache'/self.host/f'gpu{gpu}_lane{lane}',
                attempt/'worker.log')

    def popen(self, command, **kwargs):
        fds = tuple(sorted(set(kwargs.pop('pass_fds', ())) | set(self.context.fds)))
        child = subprocess.Popen(command, pass_fds=fds, **kwargs)
        atomic(self.context.attempt/f'WORKER_{child.pid}.json',
               dict(owner=identity(child.pid), command=command, started_utc=utc(),
                    inherited_lock_paths=[os.readlink(f'/proc/self/fd/{fd}') for fd in fds]))
        return child

    def run(self, task, gpu, campaign, episodes, lane, attempt, claim_fd, gpu_fd, lane_fd):
        self.context.attempt = attempt
        self.context.fds = (claim_fd, gpu_fd, lane_fd)
        return cf.task_run(task, gpu, campaign.manifest, campaign.manifest_path, episodes, lane=lane)


def environment_failure(attempt, row):
    log = attempt/'worker.log'
    text = (log.read_text(errors='replace') if log.exists() else '') + row.get('error', '')
    codes = [r['exit_code'] for r in read(attempt/'scratch/STATUS.json').get('attempts', [])]
    return (any(code in (-9, -11, -15, 137) for code in codes)
            or any(word in text.lower() for word in ENV_ERRORS))


def run_claim(campaign, task, episodes, gpu, lane, host, claim, gpu_handle, lane_handle, runner):
    directory = campaign.claim_path(task, episodes)
    rows = []
    for _ in range(campaign.attempt_slots(task, episodes)):
        index = len(list(directory.glob('attempt[0-9][0-9]')))
        attempt = directory/f'attempt{index:02d}'
        attempt.mkdir(exist_ok=False)
        atomic(attempt/'STARTED.json', dict(owner=identity(), host=host, gpu=gpu, lane=lane,
               task=task, episodes=episodes, manifest_sha256=campaign.digest, started_utc=utc()))
        try:
            row = runner.run(task, gpu, campaign, episodes, lane, attempt,
                             claim.fileno(), gpu_handle.fileno(), lane_handle.fileno())
        except Exception:
            row = dict(task=task, episodes=episodes, status='infrastructure_error', error=traceback.format_exc())
        row.update(hostname=host, gpu=gpu, lane=lane, attempt=str(attempt), finished_utc=utc())
        row['environment_failure'] = row.get('status') != 'complete' and environment_failure(attempt, row)
        atomic(attempt/'FINISHED.json', row)
        rows.append(row)
        if row.get('status') == 'complete' or not row['environment_failure']:
            break
    return dict(task=task, episodes=episodes, hostname=host, gpu=gpu, lane=lane,
                status='complete' if campaign.finished(task, episodes) and rows[-1]['status'] == 'complete' else 'failed', attempts=rows)


def collect(campaign, tasks, gpu_handles, sims_per_gpu, max_chunks, wait_for_peers, runner,
            poll_seconds=15):
    host = socket.gethostname()
    limit = Limit(max_chunks)
    batches = [(task, episodes) for task, episodes in campaign.batches if task in tasks]

    def lane_run(gpu, lane):
        # A restarted primary still owns the original all-eight-card lease.
        # Per-lane locks stop it from sharing a GPU/cache with an orphan worker.
        path = campaign.pool/'lanes'/host/f'gpu{gpu}_lane{lane}.lock'
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open('a') as lane_handle:
            while True:
                try:
                    fcntl.flock(lane_handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
                    break
                except BlockingIOError:
                    if (not wait_for_peers or limit.full()
                            or all(campaign.finished(t, ep) for t, ep in batches)):
                        return []
                    time.sleep(poll_seconds)
            return lane_owned(gpu, lane, lane_handle)

    def lane_owned(gpu, lane, lane_handle):
        rows = []
        while not limit.full():
            work = None
            unfinished = False
            peer_busy = False
            for task, episodes in batches:
                if campaign.finished(task, episodes):
                    continue
                unfinished = True
                handle = campaign.claim(task, episodes)
                if handle is None:
                    peer_busy = True
                    continue
                if not campaign.attempt_slots(task, episodes):
                    handle.close()
                    continue
                if not limit.take():
                    handle.close()
                    return rows
                work = (task, episodes, handle)
                break
            if work is None:
                if unfinished and peer_busy and wait_for_peers and not limit.full():
                    time.sleep(poll_seconds)
                    continue
                return rows
            task, episodes, handle = work
            try:
                rows.append(run_claim(campaign, task, episodes, gpu, lane, host, handle,
                                      gpu_handles[gpu], lane_handle, runner))
            finally:
                handle.close()
        return rows

    lanes = [(gpu, lane) for gpu in gpu_handles for lane in range(sims_per_gpu)]
    rows = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=len(lanes)) as executor:
        futures = [executor.submit(lane_run, gpu, lane) for gpu, lane in lanes]
        for future in futures:
            rows.extend(future.result())
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest', type=Path, default=DEFAULT)
    parser.add_argument('--gpus', default='0')
    parser.add_argument('--tasks')
    parser.add_argument('--sims-per-gpu', type=int, choices=(1, 2), default=1)
    parser.add_argument('--max-chunks', type=int)
    parser.add_argument('--one-chunk', action='store_true')
    parser.add_argument('--wait-for-peers', action='store_true', help='Primary full campaign waits for held chunks')
    parser.add_argument('--receipt', type=Path, help='Unique per-invocation terminal receipt for a node scheduler')
    parser.add_argument('--execute', action='store_true')
    args = parser.parse_args()
    if args.one_chunk:
        if args.max_chunks not in (None, 1):
            parser.error('--one-chunk requires --max-chunks=1 or omitted')
        args.max_chunks = 1
    if args.max_chunks is not None and args.max_chunks <= 0:
        parser.error('--max-chunks must be positive')
    host = socket.gethostname()
    campaign = Campaign(args.manifest)
    tasks = args.tasks.split(',') if args.tasks else campaign.manifest['tasks']
    assert len(tasks) == len(set(tasks)) and set(tasks) <= set(campaign.manifest['tasks'])
    gpus = [int(g) for g in args.gpus.split(',')]
    assert len(gpus) == len(set(gpus)) and all(0 <= g < 8 for g in gpus)
    plan = dict(hostname=host, execute=args.execute, gpus=gpus, tasks=tasks,
                max_chunks=args.max_chunks, sims_per_gpu=args.sims_per_gpu,
                frozen_chunks=len(campaign.batches), manifest_sha256=campaign.digest,
                output=str(campaign.output), **campaign.counts())
    print(json.dumps(plan, indent=2), flush=True)
    if not args.execute:
        return 0
    if args.receipt is not None and args.receipt.exists():
        raise FileExistsError('Keep the previous invocation receipt: '+str(args.receipt))
    def emit(status, **values):
        receipt = dict(status=status, hostname=host, utc=utc(), manifest_sha256=campaign.digest,
                       manifest=str(campaign.manifest_path), **values)
        if args.receipt is not None:
            atomic(args.receipt, receipt)
        print(json.dumps(receipt), flush=True)
    if host not in HOSTS:
        raise RuntimeError('This collection wrapper is authorized only on A100-1/2/3')
    inherited = inherited_lock_fds()
    if host == PRIMARY:
        prior = read(ROOT/'training/craft_20261102_gpu_recovery/runtime/CURRENT.json')
        if prior.get('phase') != 'TRAINING_COMPLETE':
            raise RuntimeError('A100-3 remains reserved until AUX03 is complete')
        if not all(gpu_lock_path(host, g).resolve() in inherited for g in range(8)):
            raise RuntimeError('A100-3 primary collection requires the existing data queue eight-card lease')
    campaign.prepare()
    if campaign.publish_complete():
        emit('NO_WORK', reason='ALREADY_COMPLETE', claimed_chunks=0, global_complete=True, **campaign.counts())
        return 0
    with contextlib.ExitStack() as stack:
        gpu_handles = {}
        for gpu in gpus:
            handle = acquire_gpu(host, gpu, inherited)
            if handle is not None:
                gpu_handles[gpu] = stack.enter_context(handle)
        if not gpu_handles:
            window = admission.decision()
            emit('SKIPPED', reason='NO_IDLE_GPU' if window['allowed'] else 'WAIT_NIGHT_WINDOW',
                 admission=window, claimed_chunks=0, global_complete=False)
            return 0
        directory = campaign.pool/'runs'/host/f'{time.time_ns()}_pid{os.getpid()}'
        directory.mkdir(parents=True, exist_ok=False)
        atomic(directory/'STARTED.json', dict(**plan, owner=identity(), acquired_gpus=list(gpu_handles), utc=utc()))
        stopping = threading.Event()
        def heartbeat():
            while not stopping.is_set():
                atomic(directory/'HEARTBEAT.json', dict(owner=identity(), phase='RUNNING', utc=utc()))
                stopping.wait(20)
        monitor = threading.Thread(target=heartbeat, daemon=True)
        monitor.start()
        try:
            rows = collect(campaign, tasks, gpu_handles, args.sims_per_gpu, args.max_chunks,
                           args.wait_for_peers, OriginalRunner(host))
            complete = campaign.publish_complete()
            success = all(row['status'] == 'complete' for row in rows)
            if args.wait_for_peers and args.max_chunks is None and set(tasks) == set(campaign.manifest['tasks']):
                success = success and complete
            result = dict(status='COMPLETE' if complete else ('PARTIAL' if success else 'FAILED'),
                          global_complete=complete, rows=rows, **campaign.counts(), finished_utc=utc())
            atomic(directory/'FINISHED.json', result)
            emit('FAILED' if not success else ('SUCCESS' if rows else 'NO_WORK'),
                 claimed_chunks=len(rows), completed_chunks=sum(r['status'] == 'complete' for r in rows),
                 global_complete=complete, run_directory=str(directory), **campaign.counts())
            return 0 if success else 1
        finally:
            stopping.set()
            monitor.join(timeout=5)


if __name__ == '__main__':
    raise SystemExit(main())
