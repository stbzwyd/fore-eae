"""Work-conserving H20 evaluation node; no training or remote connection code.

Reuse native craft workers and the early/hard durable attempts. Ready s43 jobs
win each new H20-4 allocation; missing checkpoints never idle the whole pool.
H20-1/2/3 only generate shared expert scenes, never split a model comparison.
"""
from __future__ import annotations

import argparse
import concurrent.futures
import datetime
import fcntl
import importlib.util
import json
import os
from pathlib import Path
import queue
import signal
import socket
import subprocess
import sys
import threading
import time

import admission as gpu_admission

HERE = Path(__file__).resolve().parent
E = Path(os.environ.get('FORE_POOL_SOURCE_E', str(HERE.parents[1]))).resolve()
SCALE = E/'validation/scaleup_20261104'
CRAFT = E/'eval/craft_h20_20261101'
HARD = E/'eval/hard8_20261104'
SHARED = Path(os.environ.get('FORE_POOL_SHARED_ROOT', '/data/yandong.wang/workspace/fore/h20_shared_20261104')).resolve()
POOL = SHARED/'validation/gpu_pool_20261104'
EARLY_ROOT = SHARED/'validation/scaleup_20261104_early_h20'
HARD_ROOT = SHARED/'validation/hard8_20261104_h20'
HOSTS = {'h20-4': 'dsw-256313-', 'h20-3': 'dsw-256310-',
         'h20-2': 'dsw-256309-', 'h20-1': 'dsw-256308-'}
for path in (SCALE, CRAFT, E/'eval'):
    if str(path) not in sys.path: sys.path.insert(0, str(path))
import early_eval_queue as base
import s43_priority_20261104 as s43
sys.path.insert(0,str(E/'eval/hard_pool_20261105'))
from priority import pending as hard_work_pending

# New wrappers may be deployed separately from the source E tree. These are
# process-local constants only; no frozen source or model manifest is edited.
base.E = E
base.SHARED = SHARED

read, atomic, utc = base.read, base.atomic, base.utc
LOCAL = threading.local()
ORIGINAL_ACQUIRE = base.acquire
ARGS = None


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    value = importlib.util.module_from_spec(spec)
    sys.modules[name] = value; spec.loader.exec_module(value)
    return value


def ready(job):
    """Cheap readiness only; the original launcher does full source checking."""
    checkpoint = Path(job.get('checkpoint', '/__missing_checkpoint'))
    leaves = ['params/_METADATA']
    if job.get('checkpoint_layout') != 'params_assets_verified': leaves += ['_CHECKPOINT_METADATA']
    if not all((checkpoint/leaf).is_file() for leaf in leaves): return False
    receipt = read(job.get('checkpoint_receipt', '/__missing_receipt'))
    return receipt.get('status') == 'PASS' and receipt.get('verified') is True


def cancelled_craft(job):
    """Persistent user cancellation applies only to future attempts."""
    policy = read(CRAFT/'CANCEL_NEW_JOBS.json')
    return (job.get('model_group') in policy.get('model_groups', []) or
            job.get('name') in policy.get('names', []))


def apply_craft_cancellations(jobs, states):
    for job in jobs:
        rec = states.get(job['name'], {})
        if cancelled_craft(job) and rec.get('status') not in {'COMPLETE', 'RUNNING', 'FAILED', 'CANCELLED_BY_USER'}:
            states[job['name']] = dict(rec, status='CANCELLED_BY_USER', cancelled_utc=utc(),
                reason='User stopped future AUX03/9000 evaluations; existing results and live attempt retained',
                cancellation_policy=str(CRAFT/'CANCEL_NEW_JOBS.json'))


def select_craft(jobs, states, is_ready=ready):
    """No registration/checkpoint gate on independent jobs. E1 still follows E0."""
    by_name = {j['name']: j for j in jobs}
    e0_done = all(states.get(name, {}).get('status') in s43.TERMINAL for name in s43.E0)
    eligible_s43 = s43.E1 if e0_done else s43.E0
    def pending(name):
        return (states.get(name, {}).get('status') not in {'COMPLETE', 'FAILED', 'RUNNING', 'CANCELLED_BY_USER'}
                and not cancelled_craft(by_name[name]))
    high = [by_name[n] for n in eligible_s43 if n in by_name and pending(n) and is_ready(by_name[n])]
    ordinary = [j for j in jobs if j['name'] not in s43.EXPECTED and pending(j['name']) and is_ready(j)]
    return high, ordinary


def craft_pending():
    if ARGS.host_key != 'h20-4': return []
    registry = read(CRAFT/'REGISTRY.json').get('jobs', [])
    states = read(CRAFT/'runtime/state.json').get('jobs', {})
    high, _ = select_craft(registry, states)
    return [j['name'] for j in high]


def node_dir(): return POOL/'nodes'/ARGS.host_key
def request_dir(): return node_dir()/'requests'
def pause_pending():
    path = node_dir()/'PAUSE.json'
    return ['PAUSED_NEW_ALLOCATIONS', str(path)] if path.exists() else []


def night_pending():
    """A closed allocation window is an ordinary wait, never a job failure."""
    window = gpu_admission.decision()
    return [] if window['allowed'] else ['WAIT_NIGHT_WINDOW', window.get('next_open_beijing')]


def pilot_training_pending():
    """Let four cards become free together; do not reserve or stop a worker."""
    if ARGS.host_key != 'h20-4': return []
    path = SHARED/'training/small_pilots_20261105/runtime_h20/H204_GANG_REQUEST.json'
    value = read(path)
    if not value.get('ready') or not value.get('pending_arms'): return []
    try:
        stamp = datetime.datetime.fromisoformat(value['utc'].replace('Z', '+00:00')).timestamp()
    except (KeyError, ValueError, TypeError): return []
    if not -60 <= time.time()-stamp <= 600: return []
    return ['WAIT_PILOT_FOUR_GPU_TRAINING', str(path)]


def layer4_pending():
    """Yield spare cards only to a fresh, bound and executable layer4 request."""
    if ARGS.host_key != 'h20-4': return []
    path = SHARED/'eval/blind_prompt_20261105/runtime/READY_PENDING.json'
    value = read(path)
    pending = value.get('pending_jobs', 0)
    slots = value.get('available_slots', 0)
    if (value.get('machine') != 'h20-4' or value.get('ready') is not True or
            not isinstance(pending, int) or pending <= 0 or not isinstance(slots, int) or slots <= 0): return []
    try:
        stamp = datetime.datetime.fromisoformat(value['utc'].replace('Z', '+00:00')).timestamp()
    except (KeyError, ValueError, TypeError): return []
    if not -60 <= time.time()-stamp <= 180: return []
    return ['WAIT_READY_LAYER4', str(path)]


def request_value(job, component):
    is_scene = job['name'].startswith('scene_')
    # Existing-model unseen16 gets first allocation, hard8 can use any other
    # free GPU once earlier requests are allocated; there is no two-card cap.
    rank = 10 if component == 'early' else 20
    if component == 'scenes': rank = 30
    return dict(owner=base.identity(os.getpid()), thread=threading.get_ident(),
                host=socket.gethostname(), host_key=ARGS.host_key, component=component,
                name=job['name'], rank=rank, created_ns=time.time_ns(), phase='WAITING',
                scene=job.get('_scene'), is_scene=is_scene, utc=utc())


def waiting_requests():
    rows = []
    for path in request_dir().glob('*.json'):
        row = read(path)
        if row.get('phase') == 'WAITING' and base.alive(row.get('owner', {})):
            rows.append((path, row))
    return sorted(rows, key=lambda x: (x[1]['rank'], x[1]['created_ns'], str(x[0])))


def pool_priority():
    if pause_pending(): return pause_pending()
    if night_pending(): return night_pending()
    if pilot_training_pending(): return pilot_training_pending()
    path = getattr(LOCAL, 'request', None)
    if path is not None:
        row = read(path)
        # Native attempt loops back here before an environment retry. Its
        # previous GPU/scene locks have already been closed in finally.
        if row.get('phase') in {'ALLOCATED', 'ADOPTING'}:
            row.update(phase='WAITING', utc=utc()); atomic(path, row)
    return craft_pending() or (['WAIT_HARD_PRIORITY'] if hard_work_pending() else []) or layer4_pending()


def scene_lock(scene):
    if not scene: return None
    path = POOL/'scene_claims'/(scene['campaign']+'_'+scene['task']+'.lock')
    path.parent.mkdir(parents=True, exist_ok=True)
    handle = path.open('a')
    # Shared output claim only: let both NFS UIDs open a lock created by us.
    # Existing locks owned by the other UID are used, never chmod attempted.
    if os.fstat(handle.fileno()).st_uid == os.getuid():
        os.fchmod(handle.fileno(), 0o666)
    try: fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        handle.close(); raise
    # Respect an old full-task worker too, even if it predates pool claims.
    native = Path(scene['root'])/'runtime'/scene['task']/'task.lock'
    try:
        if native.exists():
            with native.open('a') as old:
                fcntl.flock(old, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        handle.close(); raise
    return handle


def host_gpu_lock_dirs(host_key, hostname):
    if host_key == 'h20-4':
        return [E/'validation', E/'validation/recovery_20261026']
    directories = [POOL/'host_gpu_locks'/hostname]
    if host_key == 'h20-3':
        # Preserve the previous H20-3 lock contract when its local namespace
        # mirror exists. Never apply shared-source E/gpuN locks across hosts.
        old_default = '/data/yandong.wang/workspace/fore/v2/runs/20261020_eae'
        candidate = os.environ.get('FORE_POOL_LEGACY_E', old_default)
        if candidate:
            legacy = Path(candidate).resolve()
            try: legacy.relative_to(SHARED)
            except ValueError:
                if legacy.exists(): directories += [legacy/'validation', legacy/'validation/recovery_20261026']
    return directories


def host_acquire(gpu):
    if not gpu_admission.allow_new_work(): return None
    if ARGS.host_key == 'h20-4':
        handles = ORIGINAL_ACQUIRE(gpu)
        # Resource inspection can straddle 08:00. Never retain a fresh lease
        # once the window closes; pre-existing worker leases are not revisited.
        if handles and not gpu_admission.allow_new_work():
            for handle in handles: handle.close()
            return None
        return handles
    handles = []
    try:
        for directory in host_gpu_lock_dirs(ARGS.host_key, socket.gethostname()):
            directory.mkdir(parents=True, exist_ok=True)
            handle = (directory/f'gpu{gpu}.lock').open('a'); handles.append(handle)
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        rows = subprocess.check_output(['nvidia-smi', '--query-gpu=index,uuid,memory.used',
                                       '--format=csv,noheader,nounits'], text=True, timeout=20)
        row = next([v.strip() for v in r.split(',')] for r in rows.splitlines() if int(r.split(',')[0]) == gpu)
        apps = subprocess.check_output(['nvidia-smi', '--query-compute-apps=gpu_uuid,pid',
                                       '--format=csv,noheader,nounits'], text=True, timeout=20)
        if int(row[2]) > 256 or any(r.split(',')[0].strip() == row[1] for r in apps.splitlines() if r.strip()):
            raise BlockingIOError('GPU occupied; no process stopped')
        if not gpu_admission.allow_new_work():
            raise BlockingIOError('Night allocation window closed before lease completed')
        return handles
    except BlockingIOError:
        for handle in handles: handle.close()
        return None
    except Exception:
        for handle in handles: handle.close()
        raise


def acquire(gpu):
    """Serialize assignment, then retain original GPU locks through the worker."""
    if pause_pending() or not gpu_admission.allow_new_work(): return None
    path = getattr(LOCAL, 'request', None)
    if path is None: return host_acquire(gpu)
    mutex = node_dir()/'allocation.lock'; mutex.parent.mkdir(parents=True, exist_ok=True)
    with mutex.open('a') as guard:
        fcntl.flock(guard, fcntl.LOCK_EX)
        if pause_pending() or not gpu_admission.allow_new_work(): return None
        if craft_pending() or pilot_training_pending() or hard_work_pending() or layer4_pending(): return None
        waiting = waiting_requests()
        # A task owned on another node cannot hold up independent candidates.
        claim = None; winner = None
        for candidate, row in waiting:
            try: lock = scene_lock(row.get('scene'))
            except BlockingIOError: continue
            winner = candidate
            if candidate == path: claim = lock
            elif lock: lock.close()
            break
        if winner != path: return None
        try:
            locks = host_acquire(gpu)
            if not locks:
                if claim: claim.close()
                return None
            if claim: locks.append(claim)
            row = read(path); row.update(phase='ALLOCATED', gpu=gpu, utc=utc()); atomic(path, row)
            return locks
        except Exception:
            if claim: claim.close()
            raise


class PoolMixin:
    component = ''

    def environment(self, *args, **kwargs):
        if os.environ.get('FORE_POOL_SIM_PYTHON'):
            import eae_launch
            eae_launch.SIM = sim_python()
        return base.Campaign.environment(self, *args, **kwargs)

    def await_priority(self):
        # Native attempt rechecks ready s43 and request order at every GPU try.
        return

    def lane_width(self, jobs, gpu):
        if not gpu: return 1
        # All nodes may encounter the same claimed first eight scenes. Expose
        # the remaining scene tasks to the shared claim picker too; these are
        # CPU waiters, while physical GPU concurrency remains lock-bounded.
        limit = 64 if jobs and all(j['name'].startswith('scene_') for j in jobs) else len(ARGS.gpu_list)
        return min(limit, len(jobs))

    def batch(self, label, jobs, gpu=True):
        pending = queue.Queue()
        for job in jobs: pending.put(job)
        def lane():
            rows = []
            while True:
                try: job = pending.get_nowait()
                except queue.Empty: return rows
                try: result = self.attempt(job)
                except Exception as exc:
                    result = dict(status='FAILED', error=repr(exc), utc=utc())
                    atomic(self.runtime/'job_errors'/(job['name']+'.json'), result)
                rows.append(dict(name=job['name'], **result))
        width = self.lane_width(jobs, gpu)
        rows = []
        with concurrent.futures.ThreadPoolExecutor(max_workers=max(width, 1)) as executor:
            futures = [executor.submit(lane) for _ in range(width)]
            while futures:
                done, _ = concurrent.futures.wait(futures, timeout=10, return_when=concurrent.futures.FIRST_COMPLETED)
                self.state('RUNNING', stage=label, queued=pending.qsize(), lanes=len(futures),
                           max_gpus=len(ARGS.gpu_list), pool_dispatch=True, host_key=ARGS.host_key,
                           allocation_window=gpu_admission.decision())
                for future in done: rows.extend(future.result()); futures.remove(future)
        atomic(self.runtime/(label+'.json'), dict(utc=utc(), results=rows, pool_dispatch=True))
        self.failures.extend(row for row in rows if row['status'] != 'COMPLETE')
        return rows

    def one_attempt(self, job):
        if not job.get('gpu', True): return base.Campaign.attempt(self, job)
        row = request_value(job, self.component)
        if any(base.child_alive(p.parent) for p in (self.runtime/'jobs'/job['name']).glob('attempt*/STARTED.json')):
            row['phase'] = 'ADOPTING'
        path = request_dir()/(f'{os.getpid()}_{threading.get_ident()}_{time.time_ns()}.json')
        atomic(path, row); LOCAL.request = path
        try: return base.Campaign.attempt(self, job)
        finally:
            row = read(path); row.update(phase='DONE', utc=utc()); atomic(path, row)
            archive = request_dir()/'completed'/path.name
            archive.parent.mkdir(parents=True, exist_ok=True); path.replace(archive)
            LOCAL.request = None

    def scene_attempt(self, job):
        scene = job['_scene']; root = Path(scene['root']); task = scene['task']
        task_dir = root/'runtime'/task
        while not read(task_dir/'COMPLETE.json').get('complete'):
            progress = read(task_dir/'progress.json'); index = progress.get('next_index', 0)
            name = job['name'] + '_candidate' + str(index)
            piece = dict(job, name=name, command=[str(sim_python()), '-B', '-u', str(HERE/'scene_piece.py'),
                '--campaign', scene['campaign'], '--root', str(root), '--task', task])
            result = self.one_attempt(piece)
            if result['status'] != 'COMPLETE': return result
            new = read(task_dir/'progress.json').get('next_index', 0)
            if new == index and not read(task_dir/'COMPLETE.json').get('complete'):
                return dict(status='FAILED', error='Scene candidate did not advance and panel is incomplete', utc=utc())
        return dict(status='COMPLETE', utc=utc(), scene_candidates_preserved=True)

    def attempt(self, job):
        if job['name'].startswith('scene_') and not job.get('_scene'):
            task = job['name'][len('scene_'):]
            job = dict(job, _scene=dict(campaign=self.component, task=task, root=str(self.scenes)))
            # Existing durable whole-task workers are adopted unchanged before
            # new per-candidate work, never terminated or duplicated.
            previous = list((self.runtime/'jobs'/job['name']).glob('attempt*/STARTED.json'))
            if previous:
                result = self.one_attempt(job)
                if result['status'] != 'COMPLETE': return result
        return self.scene_attempt(job) if job.get('_scene') else self.one_attempt(job)


def sim_python():
    if os.environ.get('FORE_POOL_SIM_PYTHON'): return Path(os.environ['FORE_POOL_SIM_PYTHON'])
    import eae_launch
    return eae_launch.SIM


def install_campaign(component):
    base.priority_pending = pool_priority; base.acquire = acquire
    if component == 'early':
        class Campaign(PoolMixin, base.Campaign): pass
        Campaign.component = 'early'
        return Campaign
    hard = load_module('_pool_hard_campaign', HARD/'campaign_queue.py')
    class Campaign(PoolMixin, hard.Campaign): pass
    Campaign.component = 'hard'
    return Campaign


def hard_addition_pending():
    return ((HARD/'MODEL_REGISTRY_BN43_20261105.json').is_file() and
            not (ARGS.hard_root/'bn43_20261105/ALL_TERMINAL.json').exists())


def run_campaign(component):
    root = ARGS.early_root if component == 'early' else ARGS.hard_root
    models = ARGS.early_models if component == 'early' else ARGS.hard_models
    campaign = install_campaign(component)(root, models, ARGS.gpu_list)
    if (read(campaign.runtime/'CURRENT.json').get('phase') in base.TERMINAL and
            not (component == 'hard' and hard_addition_pending())): return 0
    atomic(root/'POOL_ADOPTION_20261104.json', dict(utc=utc(), source_entry=str(Path(__file__)),
        host_key=ARGS.host_key, max_gpu_cards=len(ARGS.gpu_list), old_two_card_limit_superseded=True,
        original_models_and_batch_unchanged=True, ready_s43_first=True))
    try: campaign.run()
    except Exception as exc:
        campaign.state('RECOVERY_REQUIRED', error=repr(exc), pool_dispatch=True); raise
    return 0


def run_craft():
    import controller_r2 as native
    old_reconcile, old_resources, old_jobs = native.reconcile, native.resources, native.jobs_and_phase2
    def jobs():
        rows, phase = old_jobs()
        # Resident node must also receive future registration after training.
        return list(rows), dict(phase, selection_complete=False)
    def reconcile(state, rows):
        old_reconcile(state, rows)
        apply_craft_cancellations(rows, state.setdefault('jobs', {}))
        high, ordinary = select_craft(rows, state.get('jobs', {}))
        if pilot_training_pending() or hard_work_pending(): ordinary = []
        rows[:] = [dict(j, schedule_priority=[0, *j.get('schedule_priority', [])]) for j in high]
        rows += [dict(j, schedule_priority=[1, *j.get('schedule_priority', [])]) for j in ordinary]
        state['pool_ready_priority'] = dict(ready_s43=[j['name'] for j in high],
            ordinary_ready=[j['name'] for j in ordinary], no_wait_for_unregistered_checkpoint=True)
    def resources(state):
        window = gpu_admission.decision()
        state['pool_allocation_window'] = dict(utc=utc(), **window)
        if not window['allowed']: return []
        if pause_pending():
            state['pool_pause'] = dict(utc=utc(), path=str(node_dir()/'PAUSE.json'), existing_workers_preserved=True)
            return []
        state.pop('pool_pause', None)
        since = state.setdefault('idle_since', {})
        for gpu in ARGS.gpu_list: since[str(gpu)] = min(since.get(str(gpu), time.time()), time.time()-91)
        return [gpu for gpu in old_resources(state) if gpu in ARGS.gpu_list]
    native.jobs_and_phase2, native.reconcile, native.resources = jobs, reconcile, resources
    return native.run()


def scene_jobs():
    jobs = []
    for component, root, tasks in [('early', ARGS.early_root, base.tasks()),
                                   ('hard', ARGS.hard_root, read(HARD/'PLAN.json')['tasks50'])]:
        for task in tasks:
            scenes = root/'fresh_scenes'
            if not read(scenes/'runtime'/task/'COMPLETE.json').get('complete'):
                jobs.append(dict(name='scene_'+component+'_'+task, sim=True, command=[],
                    _scene=dict(campaign=component, root=str(scenes), task=task)))
    return jobs


def run_scenes():
    base.priority_pending = pool_priority; base.acquire = acquire
    class SceneCampaign(PoolMixin, base.Campaign): component = 'scenes'
    campaign = SceneCampaign(node_dir()/'scenes', ARGS.early_models, ARGS.gpu_list)
    campaign.runtime.mkdir(parents=True, exist_ok=True)
    with (campaign.runtime/'queue.lock').open('a') as guard:
        fcntl.flock(guard, fcntl.LOCK_EX | fcntl.LOCK_NB)
        jobs = scene_jobs()
        if jobs: campaign.batch('shared_scene_candidates', jobs)
        campaign.state('COMPLETE_WITH_ERRORS' if campaign.failures else 'COMPLETE',
                       failures=campaign.failures, host_key=ARGS.host_key,
                       policy_jobs_started=0, shared_scene_tasks_only=True)
    return 0


def child_arguments(component):
    return [sys.executable, '-B', '-u', str(Path(__file__).resolve()), '--component', component,
            '--host-key', ARGS.host_key, '--gpus', ARGS.gpus,
            '--early-root', str(ARGS.early_root), '--hard-root', str(ARGS.hard_root),
            '--early-models', str(ARGS.early_models), '--hard-models', str(ARGS.hard_models)]


def child_status(component):
    if component == 'craft':
        value = read(CRAFT/'runtime/state.json')
        return value.get('heartbeat_utc'), value.get('phase')
    root = ARGS.early_root if component == 'early' else ARGS.hard_root
    if component == 'scenes': root = node_dir()/'scenes'
    value = read(root/'runtime/CURRENT.json')
    return value.get('utc'), value.get('phase')


class AdoptedChild:
    """Popen-compatible view of our surviving CPU component after node restart."""
    def __init__(self, owner, component):
        self.owner = owner; self.component = component
        self.pid = owner['pid']; self.returncode = None

    def poll(self):
        if self.returncode is None and not base.alive(self.owner):
            _, phase = child_status(self.component)
            self.returncode = 0 if phase in base.TERMINAL else 1
        return self.returncode

    def wait(self, timeout=None):
        deadline = time.monotonic() + (timeout if timeout is not None else 3600)
        while self.poll() is None:
            if time.monotonic() >= deadline: raise subprocess.TimeoutExpired('adopted CPU component', timeout)
            time.sleep(0.1)
        return self.returncode


def adopt_components(previous, components):
    adopted = {}
    for component in components:
        owner = previous.get('components', {}).get(component, {}).get('owner')
        if not owner or not base.alive(owner): continue
        try:
            argv = Path('/proc', str(owner['pid']), 'cmdline').read_bytes().decode().split('\0')
            valid = (str(Path(__file__).resolve()) in argv and
                     argv[argv.index('--component')+1] == component and
                     argv[argv.index('--host-key')+1] == ARGS.host_key)
        except (OSError, ValueError, IndexError): valid = False
        if valid: adopted[component] = AdoptedChild(owner, component)
    return adopted


def supervise():
    directory = node_dir(); directory.mkdir(parents=True, exist_ok=True)
    with (directory/'node.lock').open('a') as guard:
        fcntl.flock(guard, fcntl.LOCK_EX | fcntl.LOCK_NB)
        components = ['craft', 'early', 'hard'] if ARGS.host_key == 'h20-4' else ['scenes']
        previous = read(directory/'CURRENT.json')
        children = adopt_components(previous, components)
        retries = dict(previous.get('retries', {}))
        done = set(previous.get('completed', [])) - set(children)
        born = {key: time.time() for key in children}
        owners = {key: child.owner for key, child in children.items()}
        if children:
            atomic(directory/f'adopted_components_{time.time_ns()}.json',
                   dict(utc=utc(), components=owners, gpu_workers_untouched=True))
        while True:
            if 'hard' in done and hard_addition_pending():
                done.remove('hard')
                retries.pop('hard', None)
            for component in components:
                child = children.get(component)
                if child is not None and child.poll() is None:
                    stamp, phase = child_status(component)
                    try: heartbeat = datetime.datetime.fromisoformat(stamp).timestamp()
                    except (TypeError, ValueError): heartbeat = born[component]
                    if time.time()-max(born[component], heartbeat) <= 1200: continue
                    # Only our stale CPU component is restarted. Its detached
                    # durable GPU runner and all training processes survive.
                    if base.alive(owners[component]): os.kill(child.pid, signal.SIGTERM)
                    try: child.wait(timeout=15)
                    except subprocess.TimeoutExpired: continue
                    atomic(directory/f'stale_{component}_{time.time_ns()}.json',
                           dict(utc=utc(), owner=owners[component], prior_phase=phase,
                                gpu_workers_preserved=True))
                if child is not None:
                    if child.returncode == 0 and component != 'craft': done.add(component)
                    elif child.returncode not in (0, 5): retries[component] = retries.get(component, 0)+1
                    children.pop(component, None)
                if component in done or retries.get(component, 0) > 3: continue
                with (directory/f'{component}_{time.time_ns()}.log').open('x') as stream:
                    children[component] = subprocess.Popen(child_arguments(component), cwd=E,
                        stdin=subprocess.DEVNULL, stdout=stream, stderr=subprocess.STDOUT, start_new_session=True)
                born[component] = time.time(); owners[component] = base.identity(children[component].pid)
            rows = {key: dict(owner=owners.get(key) if child.poll() is None else None,
                             returncode=child.poll(), retries=retries.get(key, 0),
                             adopted=isinstance(child, AdoptedChild)) for key, child in children.items()}
            atomic(directory/'CURRENT.json', dict(phase='RESIDENT', utc=utc(), owner=base.identity(os.getpid()),
                host_key=ARGS.host_key, components=rows, completed=sorted(done), retries=retries,
                ready_s43=craft_pending(), max_gpus=len(ARGS.gpu_list), no_gpu_preemption=True,
                allocation_window=gpu_admission.decision()))
            time.sleep(15)


def main():
    global ARGS
    p = argparse.ArgumentParser()
    p.add_argument('--supervise', action='store_true')
    p.add_argument('--component', choices=['craft', 'early', 'hard', 'scenes'])
    p.add_argument('--host-key', choices=list(HOSTS), default='h20-4')
    p.add_argument('--gpus', default='0,1,2,3,4,5,6,7')
    p.add_argument('--early-root', type=Path, default=EARLY_ROOT)
    p.add_argument('--hard-root', type=Path, default=HARD_ROOT)
    p.add_argument('--early-models', type=Path, default=EARLY_ROOT/'MODEL_REGISTRY.json')
    p.add_argument('--hard-models', type=Path, default=HARD_ROOT/'MODEL_REGISTRY.json')
    ARGS = p.parse_args(); ARGS.gpu_list = [int(x) for x in ARGS.gpus.split(',')]
    if not ARGS.gpu_list or len(set(ARGS.gpu_list)) != len(ARGS.gpu_list) or not set(ARGS.gpu_list) <= set(range(8)):
        p.error('Use unique physical GPU indices 0..7')
    if not (ARGS.supervise or ARGS.component):
        print(json.dumps(dict(status='PLAN_ONLY', host_key=ARGS.host_key, max_gpus=len(ARGS.gpu_list),
            priority='ready s43 E0 > ready s43 E1 after six E0 terminal > unseen16 > hard8',
            missing_checkpoint_blocks_pool=False, scene_only_hosts=['h20-1', 'h20-2', 'h20-3'],
            source_e=str(E), shared_root=str(SHARED), runtime=str(node_dir()),
            host_scoped_gpu_locks=ARGS.host_key != 'h20-4', existing_workers_untouched=True,
            allocation_window=gpu_admission.decision()), indent=2)); return 0
    if not socket.gethostname().startswith(HOSTS[ARGS.host_key]): raise RuntimeError('Wrong node for host-key')
    for path in (ARGS.early_root, ARGS.hard_root): path.resolve().relative_to(SHARED)
    if ARGS.host_key != 'h20-4' and ARGS.component not in (None, 'scenes'):
        raise RuntimeError('H20-1/2/3 currently only claim shared expert scene candidates')
    if ARGS.supervise: return supervise()
    if ARGS.component == 'craft': return run_craft()
    if ARGS.component == 'scenes': return run_scenes()
    return run_campaign(ARGS.component)


if __name__ == '__main__':
    raise SystemExit(main())
