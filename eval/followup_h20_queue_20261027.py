"""Explicit finite press/s43 H204 cohort, below existing E2-E4 evaluations."""
import argparse
import fcntl
import importlib.util
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
import time
from types import SimpleNamespace

FILE = Path(__file__).resolve()
ROOT = FILE.parents[1]
HERE = ROOT / 'validation/followup_eval_20261027'
SUPPORT = FILE.parent / 'exploration_support_20261027'
spec = importlib.util.spec_from_file_location('h20_pool', SUPPORT / 'h20_pool_v2.py')
pool = importlib.util.module_from_spec(spec); sys.modules['h20_pool'] = pool; spec.loader.exec_module(pool)
import exploration_h20_queue_20261027 as base

base.HERE = HERE
base.__file__ = str(FILE)  # Reused launcher creates independent workers of this NEW entry.
OLD_HERE = ROOT / 'validation/exploration_eval_20261027'
MODELS = [('motiona100_20261027_v2_push_press_s42', 'plain'),
          ('motiona100_20261027_v2_push_s43', 'plain'), ('explore_e1_bridge_s43', 'bridge')]
HIGHER = {'explore_e2_common_s42', 'explore_e3_textce_s42', 'explore_e4_swappref_s42'}
original_pending = base.ExplicitPool.pending
original_ready = base.ready_view
# A new provenance directory; all inventory/stat checks remain the frozen validator.
import inspect
import textwrap
scope = dict(base.recovery.__dict__)
src = inspect.getsource(base.recovery.Recovery.checkpoint_ready).replace(
    "'validation/recovery_20261026/checkpoints'", "'validation/followup_handoff_20261027/checkpoints'")
exec(compile(textwrap.dedent(src), '<finite_followup_ready_view>', 'exec'), scope)
base.ready_view = scope['checkpoint_ready']


def build_manifest():
    jobs = []
    for exp, service in MODELS:
        for kind, priority in (('e0', 0), ('e1', 1)):
            name = kind + '_followup20261027_' + exp
            job = pool.make_job(name, kind, ROOT / 'checkpoints/pi05_aloha_full_base' / exp / '5000',
                                priority=priority, exp=exp, service=service,
                                guidance_scale=1.5, port_base=65000 + len(jobs) * 20)
            job.update(gpus=4, min_gpus=1); jobs.append(job)
    registry = ROOT / 'transfers/followup_handoff_20261027/registry.json'
    helper = ROOT / 'eval/six_panel_report_20261027_r2.py'
    return dict(protocol='finite_three_followup_h204_v1', expected_host=base.HOST, jobs=jobs,
                source_plans={str(registry): pool.sha(registry), str(helper): pool.sha(helper)})


def report_ready_pairs():
    """CPU-only report triggers, after complete E0 and again after complete E1."""
    prefix = 'motiona100_20261027_v2_push_s42'
    baseline = ('e0_explore20261027_' + prefix, 'e1_explore20261027_' + prefix)
    pairs = [(baseline, ('e0_explore20261027_' + n, 'e1_explore20261027_' + n))
             for n in ('explore_e1_bridge_s42', 'explore_e2_common_s42',
                       'explore_e3_textce_s42', 'explore_e4_swappref_s42')]
    pairs += [(baseline, ('e0_followup20261027_' + MODELS[0][0], 'e1_followup20261027_' + MODELS[0][0])),
              (('e0_followup20261027_' + MODELS[1][0], 'e1_followup20261027_' + MODELS[1][0]),
               ('e0_followup20261027_' + MODELS[2][0], 'e1_followup20261027_' + MODELS[2][0]))]
    for control, method in pairs:
        complete = lambda n: pool.read(ROOT / 'eval/results' / n / 'summary.json', {}).get('complete') is True
        if not (complete(control[0]) and complete(method[0])):
            continue
        stage = 'whole_complete' if complete(control[1]) and complete(method[1]) else 'e0_complete'
        tag = pool.slug(method[0] + '_' + stage)
        intent = HERE / 'reports' / (tag + '.json')
        if intent.exists():
            continue
        label = 'followup20261027_' + tag + '_' + str(time.time_ns())
        command = [pool.SIM, '-B', str(ROOT / 'eval/six_panel_report_20261027_r2.py'),
                   '--baseline-e0', control[0], '--method-e0', method[0],
                   '--baseline-e1', control[1], '--method-e1', method[1], '--label', label]
        intent.parent.mkdir(parents=True, exist_ok=True)
        pool.atomic(intent, dict(status='INTENT', utc=pool.now(), command=command, label=label,
                                whole_status='COMPLETE' if stage == 'whole_complete' else 'WAIT_COMPLETE'))
        with intent.with_suffix('.log').open('x') as out:
            child = subprocess.Popen(command, stdin=subprocess.DEVNULL, stdout=out, stderr=subprocess.STDOUT,
                    cwd=ROOT / 'eval', env=dict(os.environ, CUDA_VISIBLE_DEVICES='', JAX_PLATFORMS='cpu'), start_new_session=True)
        pool.atomic(intent, dict(status='RUNNING', utc=pool.now(), child=pool.identity(child.pid),
                                command=command, label=label, output=str(ROOT / 'eval/results/six_panel_20261027' / (label + '.json'))))


class FinitePool(base.ExplicitPool):
    def pending(self):
        ready = original_pending(self)
        legacy = pool.read(OLD_HERE / 'manifest.json', {})
        higher = []
        for job in legacy.get('jobs', []):
            if job.get('exp') not in HIGHER:
                continue
            proof = ROOT / 'validation/exploration_handoff_20261027/checkpoints' / (job['exp'] + '.json')
            state = pool.read(OLD_HERE / 'state' / (pool.slug(job['name']) + '.json'), {})
            if proof.exists() and state.get('status') not in pool.FINISHED:
                higher.append(job['name'])
        if higher:
            for job in ready:
                self.errors[job['name']] = 'WAIT_HIGHER_PRIORITY_E2_E4: ' + ','.join(higher)
            return []
        return ready

    def tick(self):
        campaign = pool.read(ROOT / 'validation/followup_handoff_20261027/CAMPAIGN_STATUS.json', {})
        self.discover()
        for job in self.jobs:
            # self.jobs is a dict in the frozen pool; do not invent new job identities.
            record = self.jobs[job] if isinstance(self.jobs, dict) else job
            transferred = campaign.get('models', {}).get(record['exp'], {})
            state = self.state(record['name'])
            if transferred.get('status') == 'TRAINING_FAILED' and state.get('status') not in pool.LIVE | pool.FINISHED:
                pool.atomic(pool.state_path(record['name']), dict(state, status='blocked',
                    error='AUTHORIZED_TRAINING_NOT_TRIGGERED_OR_FAILED', updated_utc=pool.now()))
        super().tick()
        report_ready_pairs()
        jobs = list(self.jobs.values()) if isinstance(self.jobs, dict) else self.jobs
        if jobs and all(self.state(j['name']).get('status') in pool.FINISHED for j in jobs):
            pool.atomic(HERE / 'COMPLETE.json', dict(status='COMPLETE', utc=pool.now(), jobs={j['name']: self.state(j['name']) for j in jobs}))
            hb = pool.read(HERE / 'heartbeat.json', {}); hb.update(phase='COMPLETE', heartbeat_utc=pool.now())
            pool.atomic(HERE / 'heartbeat.json', hb)
            raise SystemExit(0)


def identity(pid):
    return pool.identity(pid)


def supervise():
    HERE.mkdir(parents=True, exist_ok=True)
    lock = (HERE / 'keeper.lock').open('a'); fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    command = [sys.executable, '-B', '-u', str(FILE), '--run']
    child = None; restarts = 0
    while True:
        if (HERE / 'COMPLETE.json').exists():
            pool.atomic(HERE / 'keeper.json', dict(status='COMPLETE', utc=pool.now(), pid=os.getpid(), restarts=restarts)); return 0
        alive = False
        if child:
            current = identity(child['pid'])
            alive = bool(current and current['state'] not in ('Z', 'X') and all(current[k] == child[k] for k in ('pid', 'start_ticks', 'uid', 'argv')))
        if not alive:
            owned = [v for p in Path('/proc').iterdir() if p.name.isdigit()
                     and (v := identity(int(p.name))) and v['uid'] == os.getuid()
                     and v['state'] not in ('Z', 'X') and v['argv'] == command]
            if len(owned) > 1:
                raise ValueError('Multiple exact followup controllers; refusing duplicate')
            if owned:
                child = owned[0]
            else:
                if child:
                    restarts += 1
                if restarts > 3:
                    pool.atomic(HERE / 'keeper.json', dict(status='STOPPED_RESTART_LIMIT', utc=pool.now(), pid=os.getpid(), restarts=restarts)); return 4
                with (HERE / 'controller.log').open('a') as f:
                    p = subprocess.Popen(command, stdin=subprocess.DEVNULL, stdout=f, stderr=subprocess.STDOUT, start_new_session=True)
                child = identity(p.pid)
        pool.atomic(HERE / 'keeper.json', dict(status='RUNNING', utc=pool.now(), pid=os.getpid(), child=child, restarts=restarts))
        time.sleep(20)


def main():
    if '--supervise' in sys.argv:
        return supervise()
    base.build_manifest = build_manifest
    base.ExplicitPool = FinitePool
    return base.main()


if __name__ == '__main__':
    raise SystemExit(main())
