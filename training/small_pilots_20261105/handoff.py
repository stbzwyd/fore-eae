"""Finite two-pilot checkpoint handoff into the existing H20-4 eval pool.

No GPU allocation here. Transfer uses the existing resumable 256-MiB SHA
transport; all new remote bytes and outputs live on canonical shared /data.
"""
from __future__ import annotations

import argparse
import copy
import fcntl
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import shlex
import socket
import subprocess
import time
import traceback

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
WORK = HERE/'handoff_runtime'
SHARED = Path('/data/yandong.wang/workspace/fore/h20_shared_20261104')
REMOTE_WORK = SHARED/'training/small_pilots_20261105/handoff_runtime'
LEGACY_E = Path('/home/yandong.wang/a100root/data/yandong.wang/workspace/fore/v2/runs/20261020_eae')
REGISTRY_DIR = LEGACY_E/'eval/craft_h20_20261101'
BATCH = 'h20_small_pilots_20261105'
ARMS = ('m2', 'weighted')
EVENTS = HERE/'runtime/eval_requests'
REMOTE_ENTRY = Path('/data/yandong.wang/workspace/fore/v2/runs/20261020_eae/training/small_pilots_20261105/handoff.py')
spec = importlib.util.spec_from_file_location('small_pilot_chunk_transport', ROOT/'transfers/craft_20261101/handoff.py')
transport = importlib.util.module_from_spec(spec)
spec.loader.exec_module(transport)
atomic, utc = transport.atomic, transport.utc


def read(path):
    try: return json.loads(Path(path).read_text())
    except FileNotFoundError: return {}


def checkpoint(arm):
    return ROOT/'checkpoints/pi05_aloha_full_base'/f'small_20261105_{arm}_main_s42'/'4000'


def validate_event(arm, value):
    if arm not in ARMS or value.get('status') != 'EVAL_READY':
        raise ValueError('Unknown pilot or unfinished event')
    if (value.get('arm') != arm or Path(value.get('checkpoint', '')) != checkpoint(arm) or
        value.get('experiment') != f'small_20261105_{arm}_main_s42' or
        value.get('stage_steps') != 4000 or value.get('total_steps') != 5000 or
        value.get('training_seed') != 42):
        raise ValueError('Pilot identity/budget does not match the approved small experiment')
    for name in ('_CHECKPOINT_METADATA', 'params/_METADATA'):
        if not (checkpoint(arm)/name).is_file():
            raise FileNotFoundError('Committed native pilot checkpoint not yet present: '+name)


def baseline_models(registry):
    values = {}
    for short, original in [('fm42', 'fm42'), ('split42', 'obj14_control_4000')]:
        old = next(j for j in registry['jobs'] if j.get('model_group') == original)
        values[short] = {k: copy.deepcopy(old[k]) for k in
            ('checkpoint', 'checkpoint_layout', 'checkpoint_receipt', 'checkpoint_evidence', 'service')}
        values[short]['training_seed'] = 42
    split = Path(values['split42']['checkpoint'])
    if (split.parent.name, split.name) != ('craft_20261101_obj14_fmonly_s42', '4000'):
        raise ValueError('Wrong matched small-data split-query bottleneck baseline')
    return values


def build_jobs(templates, model, info):
    index = ('fm42', 'split42', *ARMS).index(model)
    jobs = []
    for order, (kind, rep) in enumerate([('e0', 0), ('e0', 1), ('e1', 0)]):
        name = f'smallpilot_20261105_{model}_{kind}_r{rep}'
        job = copy.deepcopy(templates[kind]); job.update(info)
        job.update(name=name, case='smallpilot_'+model, model_group='smallpilot_'+model,
            machine='h20-4', batch_id=BATCH, comparison_batch=BATCH, training_seed=42,
            replicate=rep, panel='dev_odd' if kind == 'e0' else 'screen2',
            episodes=list(range(1,20,2)) if kind == 'e0' else list(range(20,40)),
            out=str(SHARED/'eval/results'/name), physical_out=str(SHARED/'eval/results'/name),
            attempts_root=str(SHARED/'eval/craft_h20_20261101/runtime/attempts'),
            schedule_priority=[2 if kind == 'e0' else 3, 2000+order, index],
            port_base=65000+10*(index*3+order), wait_original_drop15=False,
            small_pilot=True, total_training_updates=5000, selection='first',
            matched_baseline='smallpilot_split42', reference_baseline='smallpilot_fm42',
            test_locked=True)
        if model in ARMS: job.update(trained_check_head=False)
        jobs.append(job)
    return jobs


def register(arm, cp, receipt):
    if arm not in ARMS: raise ValueError('Unknown pilot')
    path = REGISTRY_DIR/'REGISTRY.json'
    with (REGISTRY_DIR/'registration.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        registry = read(path); old = copy.deepcopy(registry)
        if registry.get('machine') != 'h20-4': raise ValueError('Wrong target evaluation host')
        templates = read(REGISTRY_DIR/'TEMPLATES.json')
        models = baseline_models(registry)
        models[arm] = dict(checkpoint=str(cp), checkpoint_layout='native', checkpoint_receipt=str(receipt),
                           checkpoint_evidence=[], service='smallpilot_'+arm, training_seed=42)
        new = [job for name, info in models.items() for job in build_jobs(templates, name, info)]
        added = []
        for job in new:
            matches = [j for j in registry['jobs'] if j['name'] == job['name']]
            if matches and matches != [job]: raise ValueError('Existing pilot job differs: '+job['name'])
            if not matches: registry['jobs'].append(job); added.append(job['name'])
        # Preserve old top-level received/sealed bookkeeping and every old job.
        before = REMOTE_WORK/'REGISTRY_BEFORE.json'
        if not before.exists(): atomic(before, old)
        atomic(path, registry)
        atomic(REMOTE_WORK/'registrations'/(arm+'.json'), dict(status='REGISTERED', utc=utc(),
            batch_id=BATCH, names=[j['name'] for j in new], added=added, checkpoint=str(cp),
            registry=str(path), old_jobs_unchanged=True, physical_output_root=str(SHARED)))
        return registry


def remote(request, data=None):
    command = shlex.join(['/usr/bin/python3', '-B', str(REMOTE_ENTRY), '--receive',
                         '--request', json.dumps(request, separators=(',', ':'))])
    result = subprocess.run([str(transport.CLI), 'h20-4', '--purpose', 'weight_destination',
                             '--command', command], input=data or b'', capture_output=True, timeout=900)
    if result.returncode:
        raise RuntimeError('Existing H20 channel failed: '+result.stderr.decode(errors='replace')[-1500:])
    value = json.loads(result.stdout)
    if not value.get('ok'): raise RuntimeError(str(value))
    return value


def configure(receiver=False):
    transport.HERE = REMOTE_WORK if receiver else WORK
    transport.ROOT = SHARED if receiver else ROOT
    transport.EXPECTED = set(ARMS)
    transport.register = register
    transport.remote = remote


def one_pass():
    configure()
    states = {}
    for arm in ARMS:
        done = WORK/'completed'/(arm+'.json')
        if done.exists(): states[arm] = 'REGISTERED'; continue
        event = read(EVENTS/f'{arm}_5000_EVAL_READY.json')
        if not event: states[arm] = 'WAIT_CHECKPOINT'; continue
        try:
            validate_event(arm, event)
            result = transport.transfer(arm, event)
            atomic(done, dict(result, utc=utc(), event=str(EVENTS/f'{arm}_5000_EVAL_READY.json')))
            states[arm] = 'REGISTERED'
        except Exception:
            error = dict(status='RETRY_EXISTING_CHANNEL_OR_PENDING_CHECKPOINT', arm=arm,
                         utc=utc(), error=traceback.format_exc())
            atomic(WORK/'errors'/f'{arm}_{time.time_ns()}.json', error)
            states[arm] = error['status']
    value = dict(status='COMPLETE' if all(v == 'REGISTERED' for v in states.values()) else 'WAIT_OR_RETRY',
                 utc=utc(), arms=states, gpu_started=False, new_authentication=False)
    atomic(WORK/'STATE.json', value)
    return value


def watch():
    if not socket.gethostname().startswith('deepx-a100-'):
        raise RuntimeError('Pilot event watcher must read A100 shared training events')
    WORK.mkdir(parents=True, exist_ok=True)
    with (WORK/'watch.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX|fcntl.LOCK_NB)
        # A finite two-event transport, not a second GPU scheduler.
        deadline = time.monotonic()+96*3600
        while time.monotonic() < deadline:
            if one_pass()['status'] == 'COMPLETE': return 0
            time.sleep(60)
        atomic(WORK/'DEADLINE.json', dict(status='FINITE_96H_LIMIT', utc=utc(), preserved_all_attempts=True))
        return 5


def main():
    p = argparse.ArgumentParser(); p.add_argument('--watch', action='store_true')
    p.add_argument('--once', action='store_true'); p.add_argument('--receive', action='store_true')
    p.add_argument('--request'); args = p.parse_args()
    if args.receive:
        try:
            if not socket.gethostname().startswith('dsw-256313-'): raise RuntimeError('Receiver is H20-4 only')
            configure(receiver=True); value = transport.receive(json.loads(args.request))
        except Exception: value = dict(ok=False, error=traceback.format_exc())
        print(json.dumps(value), flush=True)
    elif args.watch: return watch()
    elif args.once: print(json.dumps(one_pass()))
    else: print(json.dumps(dict(status='PLAN_ONLY', arms=ARMS, batch=BATCH, shared_root=str(SHARED), gpu_started=False)))


if __name__ == '__main__':
    raise SystemExit(main())
