"""Consume the approved s43 completion once; reuse the existing CRAFT scheduler."""
import argparse
import copy
import datetime
import fcntl
import hashlib
import json
import os
from pathlib import Path
import socket
import subprocess
import time
import traceback

ROOT = Path('/data/yandong.wang/workspace/fore/v2/runs/20261020_eae')
SHARED = Path('/data/yandong_claude_xfer/fore_eae')
HERE = SHARED/'training/bottleneck_s43_20261104'
TRAIN = HERE/'runtime_h20'
WORK = HERE/'eval_registration'
EVAL = ROOT/'eval/craft_h20_20261101'
BATCH = 'h20_bottleneck_s43_confirmation_20261104'
EXP43 = 'craft_20261104_obj14_fmonly_s43'
EXP42 = 'craft_20261101_obj14_fmonly_s42'
GROUPS = ('bns43_fm42', 'bns43_control42', 'bns43_control43')


def utc(): return datetime.datetime.now(datetime.timezone.utc).isoformat()
def read(p): return json.loads(p.read_text()) if p.exists() else {}
def atomic(p, value):
    p.parent.mkdir(parents=True, exist_ok=True)
    temp = p.with_name(p.name + '.' + str(os.getpid()) + '.tmp')
    temp.write_text(json.dumps(value, indent=2) + '\n'); os.replace(temp, p)
def digest(value): return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def completion():
    terminal = read(TRAIN/'jobs/control/TERMINAL.json')
    event = read(TRAIN/'eval_requests/control4000.json')
    if terminal.get('status') != 'COMPLETE': return None
    if terminal.get('exit_code') != 0 or terminal.get('durable_step') != 4000:
        raise ValueError('COMPLETE control has inconsistent native completion')
    cp = SHARED/'checkpoints/pi05_aloha_full_base'/EXP43/'4000'
    if not event: return None
    if event.get('status') != 'READY_FOR_H20_DEV' or Path(event['checkpoint']) != cp:
        raise ValueError('Unexpected s43 checkpoint request')
    for leaf in ('_CHECKPOINT_METADATA', 'params/_METADATA'):
        if not (cp/leaf).is_file(): return None
    return cp, terminal, event


def models(registry, cp):
    # Preserve original baseline groups: the old transfer expects exactly
    # three jobs named model_group=fm42 and fixed s42 method groups.
    out = {}
    for group, original in zip(GROUPS[:2], ('fm42', 'obj14_control_4000')):
        source = [j for j in registry['jobs'] if j.get('model_group') == original]
        if not source: raise FileNotFoundError('Baseline not registered yet: ' + original)
        source = source[0]
        if group == GROUPS[1] and (Path(source['checkpoint']).parent.name != EXP42 or Path(source['checkpoint']).name != '4000'):
            raise ValueError('Wrong s42 control checkpoint')
        out[group] = {k: copy.deepcopy(source[k]) for k in (
            'checkpoint', 'checkpoint_layout', 'checkpoint_receipt', 'checkpoint_evidence', 'service')}
        out[group]['training_seed'] = 42
    receipt = WORK/'checkpoint_s43.json'
    if not receipt.exists():
        files = [cp/'_CHECKPOINT_METADATA'] + sorted(p for kind in ('params', 'assets') for p in (cp/kind).rglob('*') if p.is_file())
        atomic(receipt, dict(status='PASS', verified=True, checkpoint_dir=str(cp),
            verification='Native successful trainer exit and committed checkpoint metadata; immutable file-stat inventory, not a new full-file SHA claim',
            training_completion=str(TRAIN/'jobs/control/TERMINAL.json'),
            files=[dict(path=str(p.relative_to(cp)), size=p.stat().st_size, mtime_ns=p.stat().st_mtime_ns) for p in files]))
    out[GROUPS[2]] = dict(checkpoint=str(cp), checkpoint_layout='native', checkpoint_receipt=str(receipt),
                           checkpoint_evidence=[], service='craft', training_seed=43)
    return out


def build_jobs(templates, model_info):
    jobs = []
    for kind, rep in (('e0', 0), ('e0', 1), ('e1', 0)):
        for index, group in enumerate(GROUPS):
            name = f'bnsdev_20261104_{group}_{kind}_r{rep}'
            j = copy.deepcopy(templates[kind]); j.update(model_info[group])
            j.update(name=name, case=group, model_group=group, batch_id=BATCH, machine='h20-4',
                replicate=rep, panel='dev_odd' if kind == 'e0' else 'screen2',
                episodes=list(range(1, 20, 2)) if kind == 'e0' else list(range(20, 40)),
                out=str(ROOT/'eval/results'/name), physical_out=str(SHARED/'eval/results'/name),
                schedule_priority=[0 if kind == 'e0' else 1, 1000+rep, index],
                port_base=64500+10*len(jobs), wait_original_drop15=False,
                comparison_batch=BATCH, test_locked=True)
            jobs.append(j)
    return jobs


def shared_routes(jobs):
    for job in jobs:
        for suffix in ('', '_retry1', '_retry2'):
            name = job['name'] + suffix
            for logical, physical in (
                (ROOT/'eval/results'/name, SHARED/'eval/results'/name),
                (Path('/tmp/eae_eval_cache')/name, SHARED/'cache/eae_eval'/name)):
                if os.path.lexists(logical):
                    if logical.resolve() != physical.resolve(): raise ValueError('Existing output route differs: ' + str(logical))
                    continue
                if physical.exists() and any(physical.iterdir()): raise ValueError('Unbound nonempty output: ' + str(physical))
                physical.mkdir(parents=True, exist_ok=True); logical.parent.mkdir(parents=True, exist_ok=True)
                logical.symlink_to(physical, target_is_directory=True)


def register(cp):
    with (EVAL/'registration.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        registry = read(EVAL/'REGISTRY.json'); old = copy.deepcopy(registry)
        jobs = build_jobs(read(EVAL/'TEMPLATES.json'), models(registry, cp))
        shared_routes(jobs)
        for job in jobs:
            matches = [j for j in registry['jobs'] if j['name'] == job['name']]
            if matches and matches != [job]: raise ValueError('Existing new job differs: ' + job['name'])
            if not matches: registry['jobs'].append(job)
        atomic(WORK/'REGISTRY_BEFORE.json', old) if not (WORK/'REGISTRY_BEFORE.json').exists() else None
        atomic(EVAL/'REGISTRY.json', registry)
        atomic(WORK/'JOBS.json', dict(batch_id=BATCH, jobs=jobs, source_request=str(TRAIN/'eval_requests/control4000.json')))
        atomic(WORK/'REGISTERED.json', dict(status='REGISTERED', utc=utc(), batch_id=BATCH,
            original_jobs_sha256=digest([j for j in old['jobs'] if j.get('model_group') not in GROUPS]),
            old_jobs_unchanged=True, names=[j['name'] for j in jobs], registry=str(EVAL/'REGISTRY.json')))
    return jobs


def activate_existing():
    """Adopt live original scheduler, or resume it after a previous final batch."""
    runtime = EVAL/'runtime'; runtime.mkdir(exist_ok=True)
    locks = []
    try:
        for name in ('keeper.lock', 'controller.lock'):
            h = (runtime/name).open('a'); locks.append(h)
            fcntl.flock(h, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        for h in locks: h.close()
        # A live keeper/controller consumes the append on its next 20s read.
        state = read(runtime/'state.json')
        return dict(status='WAIT_OLD_KEEPER_EXIT' if state.get('phase') in ('COMPLETE', 'COMPLETE_WITH_FAILURES') else 'EXISTING_SCHEDULER_ADOPTED', state_phase=state.get('phase'))
    try:
        state = read(runtime/'state.json')
        atomic(WORK/f'OLD_EVAL_STATE_{time.time_ns()}.json', state)
        state.update(phase='WAIT_NEXT_CHECKPOINT', heartbeat_utc=utc())
        atomic(runtime/'state.json', state)
    finally:
        for h in locks: h.close()
    log = WORK/f'existing_keeper_{time.time_ns()}.log'
    with log.open('xb') as stream:
        child = subprocess.Popen(['/usr/bin/python3', '-B', '-u', str(EVAL/'controller_r2.py'), '--supervise'],
            stdin=subprocess.DEVNULL, stdout=stream, stderr=subprocess.STDOUT, start_new_session=True,
            env=dict(os.environ, JAX_COMPILATION_CACHE_DIR=str(SHARED/'cache/jax')))
    return dict(status='EXISTING_SCHEDULER_RESUMED', pid=child.pid, log=str(log))


def watch():
    if not socket.gethostname().startswith('dsw-256313-'): raise RuntimeError('H20-4 only')
    WORK.mkdir(parents=True, exist_ok=True)
    with (WORK/'watch.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if (WORK/'COMPLETE.json').exists(): return
        deadline = time.monotonic() + 96*3600
        while time.monotonic() < deadline:
            try:
                ready = completion()
                if ready:
                    register(ready[0]); result = activate_existing()
                    if result['status'] != 'WAIT_OLD_KEEPER_EXIT':
                        atomic(WORK/'COMPLETE.json', dict(status='REGISTERED_AND_HANDED_OFF', utc=utc(), scheduler=result)); return
                atomic(WORK/'STATE.json', dict(status='WAIT_CONTROL_COMPLETE' if not ready else 'WAIT_OLD_KEEPER_EXIT', utc=utc(), pid=os.getpid(), terminal=read(TRAIN/'jobs/control/TERMINAL.json').get('status')))
            except (OSError, FileNotFoundError):
                atomic(WORK/f'RETRY_{time.time_ns()}.json', dict(utc=utc(), error=traceback.format_exc()))
            except Exception:
                atomic(WORK/'FAILED.json', dict(utc=utc(), error=traceback.format_exc())); raise
            time.sleep(30)
        atomic(WORK/'FAILED.json', dict(utc=utc(), error='96-hour registration wait deadline'))


if __name__ == '__main__':
    p = argparse.ArgumentParser(); p.add_argument('--watch', action='store_true'); args = p.parse_args()
    if args.watch: watch()
    else: print('CPU only: wait for native s43 control/4000 COMPLETE, append nine jobs, hand off to existing CRAFT controller.')
