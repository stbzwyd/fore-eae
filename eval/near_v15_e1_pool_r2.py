"""Finite H203 FM/AUX/FS E1 branch, reusing the existing pool worker lifecycle.

Default PLAN is read-only. No training, transfer, new scene panel or s43.
Only complete5000 checkpoints from the matching full_queue_r2 phase are eligible.
"""
import argparse
import datetime
import fcntl
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import random
import signal
import socket
import subprocess
import sys
import time
from types import SimpleNamespace

# Existing live controllers use this same isolated lifecycle bug-fix snapshot.
# Preload before base imports h20_pool; never replace a live controller's source.
_SUPPORT = Path(__file__).resolve().parent / 'exploration_support_20261027/h20_pool_v2.py'
_spec = importlib.util.spec_from_file_location('h20_pool', _SUPPORT)
_pool = importlib.util.module_from_spec(_spec)
sys.modules['h20_pool'] = _pool
_spec.loader.exec_module(_pool)
import exploration_h20_queue_20261027 as base
if Path(base.pool.__file__).resolve() != _SUPPORT:
    raise RuntimeError('Near-v15 requires the fixed h20_pool_v2 lifecycle snapshot')
from near_v15_eval_launch_r1 import method_spec

ROOT = base.ROOT
HERE = ROOT / 'validation/near_v15_e1_20261027_r2'
MODEL = ROOT / 'training/fore_official_v15_20261027'
TRAIN = MODEL / 'full_queue_r2'
HOST = 'dsw-256310-866b558db4-kvnfm'
PHASES = ('FM', 'AUX', 'FS')
ALLOWED_GPUS = {4, 5, 7}
_native_command = base._build_command
_native_result = base._result_check


def build_manifest():
    contract = ROOT.parent / '20261019_pi05_control_confirmation/evaluation/checkpoint030000_all50/official_eval_contract.json'
    tasks = (ROOT / 'eval/dev_8.txt').read_text().split()
    panels = base.pool.read(contract)['panels']
    scenes = [dict(task=task, **s) for task in tasks for s in panels[task]['scenes'] if s['episode'] in range(20)]
    sources = [Path(__file__), ROOT / 'eval/near_v15_eval_launch_r1.py',
        MODEL / 'server_near_v15_r2.py', MODEL / 'restore_config_r2.py', MODEL / 'model.py',
        MODEL / 'full_queue_r2.py', MODEL / 'campaign_plan.json', contract,
        ROOT / 'eval/dev_8.txt', ROOT / 'eval/eae_launch.py', ROOT / 'eval/eae_run.py',
        ROOT / 'eval/exploration_h20_queue_20261027.py',
        ROOT / 'eval/exploration_support_20261027/h20_pool_v2.py',
        ROOT / 'eval/exploration_support_20261027/recovery_20261026.py']
    return dict(protocol='official_near_v15_fixed_E1_finite_r2', expected_host=HOST,
        phases=[dict(phase=p, training_job=f'foreofficial_v15native_{p.lower()}_s42',
            eval_name=f'e1_nearv15_20261027_{p.lower()}_s42_dev8', port_base=64100+20*i)
            for i, p in enumerate(PHASES)],
        scenes=scenes, episodes_per_model=160, execute=25, replicate=0, denoise_steps=10,
        variant='base', arm='fixed', sims_per_gpu=2, allowed_gpus=sorted(ALLOWED_GPUS),
        lifecycle_snapshot=str(_SUPPORT), max_gpus_per_model=3, min_gpus_per_model=1, priority=4, training=False, transfer=False, s43=False,
        higher_priority_pools=[str(ROOT / 'validation/explore_cfg_h203_20261027'),
                               str(ROOT / 'validation/exploration_eval_20261027')],
        priority_scope='yield to runnable pending jobs of existing H203 pools; existing locks/processes always win',
        source_sha256={str(p):base.pool.sha(p) for p in sources})


def verify_manifest(manifest):
    if manifest['expected_host'] != HOST or [x['phase'] for x in manifest['phases']] != list(PHASES):
        raise ValueError('Finite phase/host contract changed')
    if len(manifest['scenes']) != 160 or len({(s['task'], s['episode']) for s in manifest['scenes']}) != 160:
        raise ValueError('Expected the existing fixed dev8 x20 panel')
    for path, expected in manifest['source_sha256'].items():
        if base.pool.sha(path) != expected:
            raise ValueError('Frozen branch source changed: ' + path)


def training_checkpoint(recipe):
    state = base.pool.read(TRAIN / 'state.json', {})
    entry = state.get('jobs', {}).get(recipe['training_job'], {})
    if entry.get('status') != 'COMPLETE':
        return None
    exp = entry['exp_name']
    expected_prefix = recipe['training_job']
    import re
    if not re.fullmatch(re.escape(expected_prefix)+r'(?:_retry\d+)?', exp):
        raise base.pool.old.Review('Phase checkpoint namespace differs')
    folder = Path(entry['folder'])
    if not folder.is_relative_to(TRAIN / 'jobs' / recipe['training_job']):
        raise base.pool.old.Review('Training proof escaped its fixed phase directory')
    proof_path = folder / 'COMPLETION.json'
    proof = base.pool.read(proof_path)
    checkpoint = ROOT / 'checkpoints/pi05_aloha_full_base' / exp / '5000'
    if (not proof or proof != entry['proof'] or proof.get('saved_step') != 5000 or
            proof.get('checkpoint') != str(checkpoint) or proof.get('exit_code') != 0):
        raise base.pool.old.Review('Training completion is not fresh5000')
    command = base.pool.read(folder / 'command.json')
    started = base.pool.read(folder / 'STARTED.json')
    exited = base.pool.read(folder / 'EXIT.json')
    argv = command['argv']
    for flag, expected in {'--phase':recipe['phase'], '--exp-name':exp,
                           '--batch-size':'16', '--fsdp-devices':'4'}.items():
        if argv.count(flag) != 1 or argv[argv.index(flag)+1] != expected:
            raise base.pool.old.Review('Training phase/recipe differs: ' + flag)
    if (str(MODEL / 'full_entry_r2.py') not in argv or '--smoke-steps' in argv or
            '--resume' in argv or started['argv'] != argv or exited.get('returncode') != 0 or
            exited.get('command_sha256') != base.pool.sha(folder / 'command.json')):
        raise base.pool.old.Review('Training command/exit identity differs')
    return checkpoint, proof_path


def checkpoint_receipt(recipe, checkpoint, completion):
    """Hash params/assets once without a GPU lock; later polls verify stat identity."""
    path = HERE / 'checkpoints' / (recipe['phase'] + '.json')
    cached = base.pool.read(path)
    completion_sha = base.pool.sha(completion)
    files = sorted(p for directory in ('params', 'assets') for p in (checkpoint / directory).rglob('*') if p.is_file())
    if not files or not any(p.is_relative_to(checkpoint / 'assets') for p in files):
        raise base.pool.old.Review('Complete native params/assets required')
    if cached:
        if (cached['checkpoint'] != str(checkpoint) or cached['completion_sha256'] != completion_sha or
                {x['path'] for x in cached['files']} != {str(p.relative_to(checkpoint)) for p in files}):
            raise base.pool.old.Review('Completed phase checkpoint identity changed')
        for row in cached['files']:
            stat = (checkpoint / row['path']).stat()
            if (stat.st_size, stat.st_mtime_ns) != (row['size'], row['mtime_ns']):
                raise base.pool.old.Review('Verified parameter file changed')
        return path
    rows = []
    last = 0
    for source in files:
        before = source.stat()
        digest = hashlib.sha256()
        with source.open('rb') as stream:
            for chunk in iter(lambda:stream.read(8*1024**2), b''):
                digest.update(chunk)
                if time.monotonic()-last > 5:
                    base.pool.atomic(HERE / 'heartbeat.json', dict(pid=os.getpid(),
                        heartbeat_utc=base.pool.now(), phase='VERIFY_LOCAL_PARAMS', file=str(source)))
                    last = time.monotonic()
        after = source.stat()
        if (before.st_size, before.st_mtime_ns) != (after.st_size, after.st_mtime_ns):
            raise base.pool.old.Review('Checkpoint changed during SHA verification')
        rows.append(dict(path=str(source.relative_to(checkpoint)), size=after.st_size,
                         mtime_ns=after.st_mtime_ns, sha256=digest.hexdigest()))
    base.pool.atomic(path, dict(status='PASS', verified=True, phase=recipe['phase'],
        checkpoint=str(checkpoint), completion_sha256=completion_sha, files=rows,
        optimizer_read=False, created_utc=base.pool.now()))
    return path


def checkpoint_ready(job):
    recipe = next(x for x in MANIFEST['phases'] if x['phase'] == job['near_phase'])
    pair = training_checkpoint(recipe)
    if pair is None:
        return False
    checkpoint, completion = pair
    receipt = checkpoint_receipt(recipe, checkpoint, completion)
    return (str(checkpoint) == job['checkpoint'] and str(receipt) == job['local_checkpoint_receipt']
            and base.pool.sha(receipt) == job['local_checkpoint_receipt_sha256'])


def build_command(job, assigned, attempt):
    command, env, output = _native_command(job, assigned, attempt)
    command = [command[0], str(ROOT / 'eval/near_v15_eval_launch_r1.py'),
               '--mode', 'run', '--phase', job['near_phase']] + command[3:]
    command[command.index('--port-base')+1] = str(job['port_base'])
    return command, env, output


def result_check(job, assignment=None):
    result = _native_result(job, assignment)
    output = ROOT / 'eval/results' / job['name']
    method = output / 'METHOD_SPEC.json'
    if base.pool.read(method) != method_spec(job['near_phase'], job['checkpoint']):
        raise base.pool.old.Review('Near-v15 phase/service contract differs')
    ready = list(output.glob('server*_ready.json'))
    if not ready:
        raise base.pool.old.Review('Native server metadata receipt missing')
    for path in ready:
        meta = base.pool.read(path)['metadata']
        if (meta['checkpoint'] != job['checkpoint'] or meta['variant'] != 'base' or
                meta['offsets'] != [] or meta['foresight'] or meta['check'] or
                meta['denoise_steps'] != 10 or meta['horizon'] != 50 or
                meta['near_v15']['phase'] != job['near_phase'] or
                meta['near_v15']['internal_action_conditioning'] != (job['near_phase'] == 'FS')):
            raise base.pool.old.Review('Actual server phase/native metadata differs')
    result['files'] += [method, *ready]
    return result


def higher_priority_pending():
    for folder in MANIFEST['higher_priority_pools']:
        folder = Path(folder)
        manifest = base.pool.read(folder / 'manifest.json', {})
        if manifest.get('expected_host') != HOST:
            continue  # H204-only work does not compete for H203 GPU4/5/7.
        errors = base.pool.read(folder / 'heartbeat.json', {}).get('errors', {})
        for job in manifest.get('jobs', []):
            state = base.pool.read(folder / 'state' / (base.pool.slug(job['name'])+'.json'), {})
            if 'WAIT_CHECKPOINT' in str(errors.get(job['name'], '')) + str(state.get('error', '')):
                continue
            checkpoint = Path(job['checkpoint']) if job.get('checkpoint') else None
            required = ([checkpoint / 'params/_METADATA', checkpoint / 'params/manifest.ocdbt']
                        if checkpoint else [])
            complete_params = bool(required) and all(p.is_file() and p.stat().st_size > 0 for p in required)
            complete_assets = checkpoint is not None and any(
                p.is_file() and p.stat().st_size > 0 for p in (checkpoint / 'assets').rglob('norm_stats.json'))
            if (job.get('gpus', 0) and job.get('priority', 0) < 4 and
                    state.get('status') not in base.pool.FINISHED | base.pool.LIVE and
                    complete_params and complete_assets):
                return job['name']
    return None


class FinitePool(base.ExplicitPool):
    def discover(self):
        for recipe in MANIFEST['phases']:
            if recipe['eval_name'] in self.jobs:
                continue
            try:
                pair = training_checkpoint(recipe)
                if pair is None:
                    self.errors[recipe['eval_name']] = 'WAIT_COMPLETE_5000'
                    continue
                checkpoint, completion = pair
                receipt = checkpoint_receipt(recipe, checkpoint, completion)
                job = base.pool.make_job(recipe['eval_name'], 'e1', checkpoint, variant='base',
                    priority=4, near_phase=recipe['phase'], port_base=recipe['port_base'],
                    local_checkpoint_receipt=str(receipt), local_checkpoint_receipt_sha256=base.pool.sha(receipt))
                job.update(gpus=3, min_gpus=1)
                self.add(job)
                self.errors.pop(recipe['eval_name'], None)
            except (OSError, ValueError, KeyError, base.pool.old.Review) as error:
                self.errors[recipe['eval_name']] = 'CHECKPOINT_REVIEW: ' + str(error)

    def import_existing(self):
        for name, job in self.jobs.items():
            state = self.state(name)
            if state.get('status') == 'complete':
                result_check(job, state)
                for path, digest in state.get('artifacts', {}).items():
                    if base.pool.sha(path) != digest:
                        raise base.pool.old.Review('Completed E1 artifact changed')

    def retire_held_controller(self):
        pass

    def nodes(self):
        rows = [r for r in base.physical_gpus() if r['index'] in ALLOWED_GPUS]
        for row in rows:
            row['idle'] = row['idle'] and base.lock_available(row['index'])
        return {'h20_3':dict(eligible=True, gpus=rows, transport={'kind':'local'}, host=HOST)}

    def pending(self):
        blocker = higher_priority_pending()
        if blocker:
            self.errors['priority'] = 'YIELD_EXISTING_H203_JOB: ' + blocker
            return []
        self.errors.pop('priority', None)
        return super().pending()

    def launch(self, job, slot, nodes):
        state = self.state(job['name'])
        attempt = state.get('retries', 0)
        log = HERE / 'logs' / f'{job["name"]}.a{attempt}.log'
        assignment = dict(state, job=job, name=job['name'], status='starting', node='h20_3',
            gpus=slot['gpus'], launch_epoch=time.time(), started_utc=base.pool.now(),
            updated_utc=base.pool.now(), log=str(log), retries=attempt)
        path = HERE / 'assignments' / f'{job["name"]}.a{attempt}.json'
        if path.exists():
            raise base.pool.old.Review('Immutable near-v15 attempt already exists')
        base.pool.atomic(path, assignment)
        base.pool.atomic(base.pool.state_path(job['name']), assignment)
        command = [base.pool.JAX, '-u', str(Path(__file__).resolve()), '--worker', str(path)]
        with path.with_suffix('.worker.log').open('x') as stream:
            child = subprocess.Popen(command, cwd=ROOT / 'eval', stdin=subprocess.DEVNULL,
                stdout=stream, stderr=subprocess.STDOUT, start_new_session=True)
        value = base.pool.identity(child.pid)
        base.pool.atomic(path.with_suffix('.launch.json'), dict(worker_pid=child.pid,
            worker_start_ticks=value['start_ticks'], worker_uid=value['uid'], worker_argv=command))


def final_report(service):
    training = base.pool.read(TRAIN / 'state.json', {}).get('jobs', {})
    status = {}
    for recipe in MANIFEST['phases']:
        evaluation = service.state(recipe['eval_name'])
        t = training.get(recipe['training_job'], {})
        if evaluation.get('status') in base.pool.FINISHED:
            status[recipe['phase']] = evaluation
        elif t.get('status') in ('FAILED', 'SKIPPED'):
            status[recipe['phase']] = dict(status='training_failed', error=t.get('error'))
        else:
            return None
    scene_index = {(x['task'], x['episode']):x for x in MANIFEST['scenes']}
    outcomes, table, inputs = {}, [], {}
    for recipe in MANIFEST['phases']:
        phase = recipe['phase']
        if status[phase]['status'] != 'complete':
            table.append(dict(phase=phase, status=status[phase]['status'], error=status[phase].get('error')))
            continue
        job = service.jobs[recipe['eval_name']]
        result_check(job, status[phase])
        rows = {}
        for key, scene in scene_index.items():
            path = ROOT / 'eval/results' / recipe['eval_name'] / key[0] / f'episode{key[1]:03d}' / 'result.json'
            row = base.pool.read(path)
            if row['seed'] != scene['seed'] or row['language'] != scene['language']:
                raise base.pool.old.Review('Fixed official E1 scene/prompt identity differs')
            rows[key] = int(bool(row['success']))
            inputs[str(path)] = base.pool.sha(path)
        outcomes[phase] = rows
        table.append(dict(phase=phase, status='complete', successes=sum(rows.values()),
                          episodes=160, rate=sum(rows.values())/160, checkpoint=job['checkpoint']))
    contrasts = []
    for candidate, reference in [('FS','AUX'), ('FS','FM'), ('AUX','FM')]:
        if candidate not in outcomes or reference not in outcomes:
            continue
        keys = sorted(scene_index)
        difference = [outcomes[candidate][k]-outcomes[reference][k] for k in keys]
        rng = random.Random(20261027)
        samples = []
        tasks = sorted({k[0] for k in keys})
        for _ in range(2000):
            total = 0
            for task in tasks:
                group = [k for k in keys if k[0] == task]
                total += sum(outcomes[candidate][k]-outcomes[reference][k]
                             for k in rng.choices(group, k=len(group)))
            samples.append(total/160)
        samples.sort()
        contrasts.append(dict(candidate=candidate, reference=reference, paired_episodes=160,
            delta=sum(difference)/160, wins=sum(x>0 for x in difference), losses=sum(x<0 for x in difference),
            scene_bootstrap_ci95=[samples[49], samples[1949]], significance_gate=False))
    report = dict(protocol=MANIFEST['protocol'], status='COMPLETE' if len(outcomes)==3 else 'COMPLETE_WITH_FAILURES',
        created_utc=base.pool.now(), exploratory_single_seed=42, table=table, contrasts=contrasts,
        fixed_panel_episodes=160, input_sha256=inputs, automatic_extra_seeds=False, behavior='original complete-task E1 success')
    path = HERE / 'COMPARISON.json'
    if path.exists():
        prior = base.pool.read(path)
        if prior['input_sha256'] != inputs:
            raise base.pool.old.Review('Completed comparison inputs changed')
        return prior
    base.pool.atomic(path, report)
    lines = ['# 官方 near-v15：固定完整任务 E1（s42 探索）', '', '| 模式 | 成功 / 160 | 成功率 |', '|---|---:|---:|']
    lines += [f'| {r["phase"]} | {r["successes"]}/160 | {r["rate"]:.2%} |' if r['status']=='complete'
              else f'| {r["phase"]} | {r["status"]} | — |' for r in table]
    lines += ['', '配对差值及区间只作探索估计，不作为新增开跑门槛。']
    lines += [f'\n{r["candidate"]} − {r["reference"]}: {r["delta"]*100:+.2f}pp；95% scene-bootstrap CI '
              f'[{r["scene_bootstrap_ci95"][0]*100:+.2f}, {r["scene_bootstrap_ci95"][1]*100:+.2f}]pp；'
              f'仅前者成功 {r["wins"]}，仅后者成功 {r["losses"]}。' for r in contrasts]
    with (HERE / 'COMPARISON.md').open('x') as stream:
        stream.write('\n'.join(lines)+'\n')
    return report


def supervise():
    """Reuse keeper identities/signalling; stop after this finite report exists."""
    from g4_keeper import identity, same_process, find_owned_service, signal_exact
    folder = HERE / 'keeper'
    folder.mkdir(exist_ok=True)
    command = [sys.executable, '-u', str(Path(__file__).resolve()), '--run']
    with (folder / 'keeper.lock').open('a') as guard:
        fcntl.flock(guard, fcntl.LOCK_EX | fcntl.LOCK_NB)
        active = find_owned_service(command)
        restarts = []
        while True:
            if (HERE / 'COMPARISON.json').is_file():
                base.pool.atomic(folder / 'state.json', dict(status='COMPLETE', heartbeat_utc=base.pool.now()))
                return 0
            heartbeat = HERE / 'heartbeat.json'
            age = time.time()-heartbeat.stat().st_mtime if heartbeat.exists() else 0
            if active and same_process(active, identity(active['pid'])) and age > 1200:
                signal_exact(active, signal.SIGTERM)
                time.sleep(2)
                if same_process(active, identity(active['pid'])):
                    signal_exact(active, signal.SIGKILL)
                active = None
            if not active or not same_process(active, identity(active['pid'])):
                active = find_owned_service(command)
                if not active:
                    restarts = [x for x in restarts if time.time()-x < 3600]
                    if len(restarts) >= 5:
                        base.pool.atomic(folder / 'state.json', dict(status='GAVE_UP', heartbeat_utc=base.pool.now()))
                        return 2
                    restarts.append(time.time())
                    with (folder / f'controller_{time.time_ns()}.log').open('x') as log:
                        child = subprocess.Popen(command, cwd=ROOT / 'eval', stdin=subprocess.DEVNULL,
                            stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
                    active = identity(child.pid)
            base.pool.atomic(folder / 'state.json', dict(status='RUNNING', heartbeat_utc=base.pool.now(),
                keeper=identity(os.getpid()), controller=active, restarts_last_hour=len(restarts)))
            time.sleep(10)


MANIFEST = None


def main():
    global MANIFEST
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group()
    group.add_argument('--prepare', action='store_true')
    group.add_argument('--run', action='store_true')
    group.add_argument('--supervise', action='store_true')
    group.add_argument('--worker', type=Path)
    args = parser.parse_args()
    path = HERE / 'manifest.json'
    if args.prepare:
        if path.exists():
            raise ValueError('Preserve frozen finite E1 manifest')
        base.pool.atomic(path, build_manifest())
        print(json.dumps(dict(status='PREPARED', manifest=str(path))))
        return 0
    MANIFEST = base.pool.read(path) if path.exists() else build_manifest()
    verify_manifest(MANIFEST)
    if not (args.run or args.supervise or args.worker):
        print(json.dumps(dict(status='PLAN', gpu=False, writes=False, manifest=MANIFEST), indent=2))
        return 0
    if not path.is_file() or socket.gethostname() != HOST:
        raise ValueError('Prepared H203 branch required; no simulation started')
    if args.supervise:
        return supervise()
    base.HERE = HERE
    base.checkpoint_ready = checkpoint_ready
    base.pool.BASE = HERE
    base.pool.build_command = build_command
    base.pool.result_check = result_check
    base.pool.local_gpus = base.physical_gpus
    if args.worker:
        assignment = base.pool.read(args.worker)
        if not set(assignment['gpus']) <= ALLOWED_GPUS:
            raise ValueError('Assignment escaped H203 GPU4/5/7')
        return base.worker(args.worker)
    options = SimpleNamespace(dry_run=False, nodes=HERE/'no_remote_nodes.json', rep1_arm=[],
        single_probe_checkpoint=None, allowed_gpus='4,5,7', manifest_data={})
    service = FinitePool(options)
    while True:
        try:
            service.tick()
            report = final_report(service)
            if report is not None:
                base.pool.atomic(HERE/'heartbeat.json', dict(pid=os.getpid(), heartbeat_utc=base.pool.now(),
                    phase=report['status'], report=str(HERE/'COMPARISON.json')))
                return 0
        except Exception as error:
            base.pool.atomic(HERE/'heartbeat.json', dict(pid=os.getpid(), heartbeat_utc=base.pool.now(),
                phase='RETRY_CONTROLLER', error=str(error)))
        time.sleep(20)


if __name__ == '__main__':
    raise SystemExit(main())
