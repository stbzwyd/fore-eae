"""Finite H20-4 E0 queue for existing models; default only prints its plan.

No queue_data import, training drain mutation, remote login or checkpoint copy.
At most two free physical GPUs, using both existing lock namespaces. All new
results, cache, durable receipts and controller logs live on real shared /data.
"""
from __future__ import annotations

import argparse
import concurrent.futures
import datetime
import fcntl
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

HERE = Path(__file__).resolve().parent
E = HERE.parents[1]
SHARED = Path('/data/yandong_claude_xfer/fore_eae')
DEFAULT_ROOT = SHARED/'validation/scaleup_20261104_early_h20'
HOST = 'dsw-256313-7c5577578f-l44qk'
PY = '/usr/bin/python3'
MODELS = ['ctrl42', 'fm42', 'bottleneck42']
ENV_ERRORS = ('modulenotfounderror', 'importerror', 'connection reset',
              'connection refused', 'broken pipe', 'no space left',
              'input/output error', 'resource temporarily unavailable',
              'cuda_error', 'cuda error', 'driver/library', 'out of memory',
              'resource_exhausted', 'infrastructure_error', 'no nvidia',
              'failed to initialize nvml', 'port ', 'timed out', 'timeouterror')
TERMINAL = {'COMPLETE', 'COMPLETE_WITH_ERRORS', 'FAILED'}


def utc():
    return datetime.datetime.now(datetime.timezone.utc).isoformat()


def read(p):
    return json.loads(Path(p).read_text()) if Path(p).exists() else {}


def atomic(p, value):
    p = Path(p); p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_name(p.name + f'.{os.getpid()}.{threading.get_ident()}.partial')
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n')
    tmp.replace(p)


def identity(pid):
    value = Path('/proc', str(pid), 'stat').read_text().rsplit(')', 1)[1].split()
    return dict(pid=pid, start_ticks=int(value[19]))


def alive(who):
    try:
        return identity(who['pid']) == who and Path('/proc', str(who['pid']), 'stat').read_text().rsplit(')', 1)[1].split()[0] != 'Z'
    except (OSError, KeyError):
        return False


def child_alive(directory):
    receipt = read(directory/'STARTED.json')
    if receipt and alive(receipt['owner']):
        return True
    trainer = read(directory/'TRAINER_PID.json')
    try:
        argv = Path('/proc', str(trainer['pid']), 'cmdline').read_bytes().decode().split('\0')[:-1]
        return argv == trainer['argv']
    except (OSError, KeyError):
        return False


def tasks():
    p = read(HERE/'EVAL_PLAN.json')
    selected = p['cf_unseen_tasks8'] + p['cf_train_tasks16'][8:]
    assert len(selected) == len(set(selected)) == 16
    return selected


def shared_root(path):
    path = Path(path).resolve()
    path.relative_to(SHARED)
    return path


def acquire(gpu):
    handles = []
    try:
        for d in (E/'validation', E/'validation/recovery_20261026'):
            d.mkdir(parents=True, exist_ok=True)
            f = (d/f'gpu{gpu}.lock').open('a'); handles.append(f)
            fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        rows = subprocess.check_output(['nvidia-smi', '--query-gpu=index,uuid,memory.used', '--format=csv,noheader,nounits'], text=True, timeout=20)
        row = next([v.strip() for v in r.split(',')] for r in rows.splitlines() if int(r.split(',')[0]) == gpu)
        apps = subprocess.check_output(['nvidia-smi', '--query-compute-apps=gpu_uuid,pid', '--format=csv,noheader,nounits'], text=True, timeout=20)
        if int(row[2]) > 256 or any(r.split(',')[0].strip() == row[1] for r in apps.splitlines() if r.strip()):
            raise BlockingIOError('GPU occupied; no process stopped')
        return handles
    except BlockingIOError:
        for h in handles: h.close()
        return None
    except Exception:
        for h in handles: h.close()
        raise


def priority_pending():
    """Yield new allocations to the already approved s43 confirmation batch."""
    current = read(E/'eval/craft_h20_20261101/runtime/state.json').get('jobs', {})
    jobs = read(E/'eval/craft_h20_20261101/REGISTRY.json').get('jobs', [])
    selected = [j for j in jobs if j.get('batch_id') == 'h20_bottleneck_s43_confirmation_20261104']
    pending = [j['name'] for j in selected if current.get(j['name'], {}).get('status') not in ('RUNNING', 'COMPLETE', 'FAILED')]
    train = SHARED/'training/bottleneck_s43_20261104/runtime_h20'
    if not selected and read(train/'jobs/control/TERMINAL.json').get('status') == 'COMPLETE':
        pending.append('WAIT_S43_EVAL_REGISTRATION')
    return pending


class Campaign:
    def __init__(self, root, models, gpus):
        self.root = shared_root(root)
        self.runtime = self.root/'runtime'
        self.scenes = self.root/'fresh_scenes'
        self.models = Path(models).resolve()
        self.gpus = gpus
        self.failures = []

    def state(self, phase, **kw):
        atomic(self.runtime/'CURRENT.json', dict(phase=phase, utc=utc(), owner=identity(os.getpid()), **kw))

    def command(self, script, *args, sim=False):
        sys.path.insert(0, str(E/'eval'))
        import eae_launch
        return [str(eae_launch.SIM) if sim else PY, '-u', '-B', str(HERE/script), *map(str, args)]

    def environment(self, directory, gpu, sim, locks):
        import eae_launch
        env = eae_launch.clean_environment()
        # Only SIM-only workers get a preselected CUDA_VISIBLE_DEVICES.
        # launch_eval must inherit physical numbering, since it selects again.
        env.pop('CUDA_VISIBLE_DEVICES', None)
        if sim:
            env = eae_launch.sim_environment(env, gpu)
            env['VK_ICD_FILENAMES'] = '/etc/vulkan/icd.d/nvidia_icd.json'
        if gpu is None:
            env.update(CUDA_VISIBLE_DEVICES='', JAX_PLATFORM_NAME='cpu')
        cache = directory/'cache'; cache.mkdir(exist_ok=True)
        env.update(OMP_NUM_THREADS='8', OPENBLAS_NUM_THREADS='1', PYTHONDONTWRITEBYTECODE='1',
                   TMPDIR=str(cache), NUMBA_CACHE_DIR=str(cache/'numba'), MPLCONFIGDIR=str(cache/'matplotlib'),
                   XDG_CACHE_HOME=str(self.root/'cache'), JAX_COMPILATION_CACHE_DIR=str(self.root/'cache/jax'),
                   HF_HOME=str(self.root/'cache/huggingface'), OPENPI_DATA_HOME=str(self.root/'cache/openpi'),
                   CUDA_CACHE_PATH=str(self.root/'cache/cuda'), TORCH_HOME=str(self.root/'cache/torch'),
                   CRAFT_LOCK_FDS=','.join(str(f.fileno()) for f in locks),
                   SCALE_EVAL_LOCK_FDS=','.join(str(f.fileno()) for f in locks))
        return env

    def attempt(self, job):
        for retry in range(4):  # Initial run plus at most 3 environment retries.
            directory = self.runtime/'jobs'/job['name']/f'attempt{retry}'
            directory.mkdir(parents=True, exist_ok=True)
            result = read(directory/'TERMINAL.json')
            if not result:
                receipt = read(directory/'STARTED.json'); locks = []; child = None
                try:
                    if not receipt and not (directory/'TRAINER_PID.json').exists():
                        gpu = None
                        if job.get('gpu', True):
                            while not locks:
                                priority = priority_pending()
                                if priority:
                                    atomic(self.runtime/'WAIT_PRIORITY.json', dict(utc=utc(), pending=priority))
                                    time.sleep(20); continue
                                for candidate in self.gpus:
                                    locks = acquire(candidate) or []
                                    if locks: gpu = candidate; break
                                if not locks: time.sleep(20)
                        env = self.environment(directory, gpu, job.get('sim', False), locks)
                        cmd = [str(x).replace('{gpu}', str(gpu)) for x in job['command']]
                        runner = [PY, '-u', '-B', str(E/'training/scaleup_20261104/train_runner.py'), '--directory', str(directory), '--', *cmd]
                        log = directory/'command.log'
                        with log.open('a') as stream:
                            child = subprocess.Popen(runner, cwd=E, env=env, stdin=subprocess.DEVNULL,
                                stdout=stream, stderr=subprocess.STDOUT, pass_fds=tuple(f.fileno() for f in locks), start_new_session=True)
                        receipt = dict(owner=identity(child.pid), command=cmd, log=str(log), gpu=gpu, utc=utc())
                        atomic(directory/'STARTED.json', receipt)
                    while child_alive(directory):
                        # Reap our direct Popen child as well; /proc may show a
                        # zombie after completion until poll() has collected it.
                        if child is not None: child.poll()
                        time.sleep(10)
                    if child is not None: child.poll()
                    ex = read(directory/'EXIT.json')
                    rc = ex.get('returncode')
                    texts = [directory/'command.log']
                    if job.get('summary'): texts += list((Path(job['summary']).parent/'logs').glob('*.log'))
                    text = '\n'.join(p.read_text(errors='replace')[-30000:] for p in texts if p.exists()).lower()
                    ok = rc == 0
                    if ok and job.get('summary'):
                        summary = read(job['summary'])
                        ok = bool(summary.get('complete', summary.get('valid_complete', False)))
                    result = dict(status='COMPLETE' if ok else 'FAILED', exit_code=rc,
                        environment_failure=(rc is None or rc in (-9, -11, -15, 137) or any(x in text for x in ENV_ERRORS)),
                        log=str(directory/'command.log'), utc=utc())
                    atomic(directory/'TERMINAL.json', result)
                except Exception as exc:
                    detail = repr(exc).lower()
                    result = dict(status='FAILED', exit_code=None, error=repr(exc), utc=utc(),
                        environment_failure=isinstance(exc, (OSError, subprocess.SubprocessError)) or any(x in detail for x in ENV_ERRORS),
                        log=str(directory/'command.log'))
                    atomic(directory/'TERMINAL.json', result)
                finally:
                    for h in locks: h.close()
            if result['status'] == 'COMPLETE': return result
            if not result['environment_failure'] or retry == 3: return result
        return result

    def batch(self, label, jobs, gpu=True):
        pending = queue.Queue()
        for job in jobs: pending.put(job)
        def lane():
            rows = []
            while True:
                try: job = pending.get_nowait()
                except queue.Empty: return rows
                try:
                    result = self.attempt(job)
                except Exception as exc:
                    result = dict(status='FAILED', error=repr(exc), utc=utc())
                    atomic(self.runtime/'job_errors'/(job['name']+'.json'), result)
                rows.append(dict(name=job['name'], **result))
        rows = []
        with concurrent.futures.ThreadPoolExecutor(max_workers=2 if gpu else 1) as pool:
            futures = [pool.submit(lane) for _ in range(2 if gpu else 1)]
            while futures:
                done, _ = concurrent.futures.wait(futures, timeout=20, return_when=concurrent.futures.FIRST_COMPLETED)
                self.state('RUNNING', stage=label, queued=pending.qsize(), lanes=len(futures), max_gpus=2)
                for f in done: rows.extend(f.result()); futures.remove(f)
        atomic(self.runtime/(label+'.json'), dict(utc=utc(), results=rows))
        self.failures.extend(r for r in rows if r['status'] != 'COMPLETE')
        return rows

    def cpu(self, name, command):
        return self.batch(name, [dict(name=name, command=command, gpu=False)], gpu=False)[0]['status'] == 'COMPLETE'

    def model_jobs(self, path):
        jobs = []
        for entry in read(path)['jobs']:
            spec = read(entry['job'])
            jobs.append(dict(name=entry['name'], command=self.command('early_launch_eval.py', '--job', entry['job'], '--gpu', '{gpu}'), summary=str(Path(spec['out'])/'summary.json')))
        return jobs

    def run(self):
        if socket.gethostname() != HOST: raise RuntimeError('H20-4 only; no A100 drain changes')
        self.runtime.mkdir(parents=True, exist_ok=True)
        lock = (self.runtime/'queue.lock').open('a'); fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if read(self.runtime/'CURRENT.json').get('phase') in TERMINAL: return
        # Freeze deployment registry, including shared/local read-only checkpoints.
        from prepare_eval import write, sha
        registry = read(self.models)
        if set(MODELS + ['b0_calibration']) - set(registry): raise ValueError('Registry must contain ctrl42/fm42/bottleneck42/b0_calibration')
        write(self.root/'MODEL_REGISTRY.json', registry)
        atomic(self.root/'CAMPAIGN.json', dict(host=HOST, tasks=tasks(), model_names=MODELS, e0_only=True,
            episodes_per_task=20, noise_replicates=[0, 1], max_gpu_cards=2,
            plan_sha256=sha(HERE/'EVAL_PLAN.json'), no_training_wait=True, no_drain_mutation=True))
        self.batch('generate_scenes', [dict(name='scene_'+t, sim=True, command=self.command('generate_eval_scenes.py', 'worker', '--root', self.scenes, '--task', t, sim=True)) for t in tasks()])
        available = [t for t in tasks() if read(self.scenes/'runtime'/t/'COMPLETE.json').get('complete')]
        atomic(self.root/'SCENE_STATUS.json', dict(requested=tasks(), complete_tasks=available, missing_tasks=[t for t in tasks() if t not in available]))
        if not available:
            self.state('COMPLETE_WITH_ERRORS', reason='No complete task panels', failures=self.failures); return
        subset = ','.join(available)
        if not self.cpu('freeze_scenes', self.command('generate_eval_scenes.py', 'freeze', '--root', self.scenes, '--tasks', subset)):
            self.state('COMPLETE_WITH_ERRORS', reason='Scene freeze failed', failures=self.failures); return
        self.cpu('candidate_support', self.command('report_e0_support.py', '--scene-root', self.scenes,
            '--cf-root', self.root/'cf_feasibility', '--output', self.root/'reports/candidate_support', sim=True))
        manifests = []
        for label, models in [('paired', ','.join(MODELS)), ('calibration', 'b0_calibration')]:
            if self.cpu('prepare_'+label, self.command('prepare_eval.py', 'jobs', '--scene-root', self.scenes,
                    '--output', self.root/label, '--models', self.root/'MODEL_REGISTRY.json', '--select', models,
                    '--label', 'early_h20_'+label, '--machine', 'h20-4', '--tasks', subset, '--e0-only')):
                manifests.append((label, self.root/label/'JOBS.json'))
        jobs = []
        # B0 calibration and expert feasibility first, then task-major model jobs
        # so paired results become usable without waiting for all models/tasks.
        for label, path in manifests:
            if label == 'calibration': jobs.extend(self.model_jobs(path))
        jobs += [dict(name='feasible_'+t, sim=True, command=self.command('cf_feasibility_worker.py', '--scene-root', self.scenes, '--output', self.root/'cf_feasibility', '--task', t, sim=True)) for t in available]
        self.batch('calibration_feasibility', jobs)
        self.cpu('expert_support', self.command('report_e0_support.py', '--scene-root', self.scenes,
            '--cf-root', self.root/'cf_feasibility', '--output', self.root/'reports/expert_support', sim=True))
        jobs = []
        for label, path in manifests:
            if label == 'paired':
                jobs.extend(sorted(self.model_jobs(path), key=lambda j: (tasks().index(read(j['command'][j['command'].index('--job')+1])['tasks'][0]), read(j['command'][j['command'].index('--job')+1])['replicate'], j['name'])))
        self.batch('paired_e0', jobs)
        for entry in read(self.root/'calibration/JOBS.json').get('jobs', []):
            spec = read(entry['job']); t = spec['tasks'][0]
            dest = self.root/'calibration_view'/t; dest.parent.mkdir(exist_ok=True)
            target = Path(spec['out'])/t
            if dest.is_symlink():
                if dest.resolve() != target.resolve(): raise ValueError('Calibration view changed')
            elif not dest.exists(): dest.symlink_to(target, target_is_directory=True)
        if (self.root/'paired/JOBS.json').exists():
            for rep in (0, 1):
                self.cpu('report_e0_'+str(rep), self.command('analyze_e0.py', '--jobs', self.root/'paired/JOBS.json',
                    '--models', ','.join(MODELS), '--replicate', rep, '--cf-root', self.root/'cf_feasibility',
                    '--calibration-root', self.root/'calibration_view', '--output', self.root/f'reports/e0_r{rep}', sim=True))
        self.state('COMPLETE_WITH_ERRORS' if self.failures else 'COMPLETE', failures=self.failures,
                   requested_tasks=16, complete_scene_tasks=len(available), results_preserved=True)


def supervise(a):
    if socket.gethostname() != HOST: raise RuntimeError('H20-4 only')
    root = shared_root(a.root); runtime = root/'runtime'; runtime.mkdir(parents=True, exist_ok=True)
    lock = (runtime/'supervisor.lock').open('a'); fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    for retry in range(4):
        if read(runtime/'CURRENT.json').get('phase') in TERMINAL: return
        with (runtime/f'controller_{retry}_{time.time_ns()}.log').open('x') as log:
            p = subprocess.Popen([PY, '-u', '-B', str(Path(__file__)), '--run', '--root', str(root), '--models', str(a.models), '--gpus', a.gpus], stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
        born = time.time(); owner = identity(p.pid)
        while p.poll() is None:
            atomic(runtime/'SUPERVISOR.json', dict(status='RUNNING', child=owner, utc=utc(), attempt=retry))
            stamp = datetime.datetime.fromisoformat(read(runtime/'CURRENT.json').get('utc', utc())).timestamp()
            if time.time() - max(stamp, born) > 1200:
                if alive(owner): os.kill(owner['pid'], signal.SIGTERM)
                p.wait(timeout=30); break
            time.sleep(20)
        if p.returncode == 0: return
    atomic(runtime/'CURRENT.json', dict(phase='FAILED', utc=utc(), reason='Controller recovery exhausted; durable workers retained'))


def main():
    p = argparse.ArgumentParser(); p.add_argument('--run', action='store_true'); p.add_argument('--supervise', action='store_true')
    p.add_argument('--root', type=Path, default=DEFAULT_ROOT)
    p.add_argument('--models', type=Path, help='Deployment JSON including three existing models and b0_calibration')
    p.add_argument('--gpus', default='0,1,2,3,4,5,6,7', help='Eligible physical GPUs; at most two used concurrently')
    a = p.parse_args(); gpus = list(map(int, a.gpus.split(',')))
    if len(set(gpus)) != len(gpus) or not gpus or not set(gpus) <= set(range(8)): p.error('Expected unique physical indices in 0..7')
    if not (a.run or a.supervise):
        print(json.dumps(dict(status='PLAN_ONLY', host=HOST, tasks=tasks(), scene_count=320, e0_model_scene_noise_pairs=1920,
            model_jobs=96, b0_jobs=16, feasibility_jobs=16, max_gpus=2, shared_root=str(a.root), no_e1=True, no_gpu_started=True), indent=2)); return
    if not a.models: p.error('--models is required for deployment')
    if socket.gethostname() != HOST: raise RuntimeError('H20-4 only; no files written on other hosts')
    if a.supervise: supervise(a)
    else:
        c = Campaign(a.root, a.models, gpus)
        try: c.run()
        except Exception as exc:
            c.state('RECOVERY_REQUIRED', error=repr(exc)); raise


if __name__ == '__main__':
    main()
