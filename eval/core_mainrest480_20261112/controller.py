"""Finite durable queue: one actual scene releases the authorized full panel."""
import argparse
import fcntl
import importlib.util
import os
import time
import traceback
from pathlib import Path
import report

H = Path(__file__).resolve().parent
E = H.parents[1]
W = E / 'validation/core_mainrest480_20261112'
s = importlib.util.spec_from_file_location('mainrest_base', E / 'eval/coverage_20261109/controller.py')
b = importlib.util.module_from_spec(s)
s.loader.exec_module(b)
b.W = W
b.N = W / 'nodes' / b.HOST
b.HERE = H
b.__file__ = str(H / 'controller.py')
c = b.c
SMOKE = 'coremainrest_B0__beat_block_hammer'


def smoke_check():
    proof = c.read(W / 'SMOKE.json')
    if proof.get('passed'):
        return True
    path = W / 'results/B0' / SMOKE / 'beat_block_hammer/episode040/result.json'
    row = c.read(path)
    if not row:
        return False
    model = next(j for j in c.read(W / 'MANIFEST.json')['jobs'] if j['name'] == SMOKE)
    d = c.read(model['descriptor'])
    scene = c.read(Path(d['scene_panel']) / 'beat_block_hammer.json')['accepted'][40]
    calls = [x['command_index'] for x in row.get('calls', [])]
    passed = bool(row.get('complete') and row.get('execute') == 25
                  and row.get('checkpoint') == d['checkpoint'] and row.get('variant') == 'base'
                  and row.get('seed') == scene['seed'] and row.get('language') == scene['language']
                  and row.get('step_limit') == 400 and row.get('replicate') == 0
                  and len(calls) >= 2 and calls[0] == 0
                  and all(y - x == 25 for x, y in zip(calls, calls[1:])))
    c.atomic(W / 'SMOKE.json', dict(passed=passed, source=str(path), utc=c.utc(),
                                  command_indices=calls, execute=row.get('execute'),
                                  checkpoint=row.get('checkpoint'), seed=row.get('seed'),
                                  step_limit=row.get('step_limit'), steps=row.get('steps'),
                                  success=row.get('success'), meaning='Technical smoke only; first scene retained in full panel'))
    return passed


def ready(j):
    cp = Path(j['checkpoint'])
    return (cp / 'params/_METADATA').is_file() and (cp / '_CHECKPOINT_METADATA').is_file() and (cp / 'assets').is_dir()


b.checkpoint_ready = ready
base_refresh = b.refresh


def refresh(j):
    state = base_refresh(j)
    if state['status'] == 'PENDING':
        if c.read(W / 'CPU_CHECK.json').get('status') != 'PASS':
            state['status'] = 'WAIT_CPU_CHECK'
        elif j['name'] != SMOKE and not smoke_check():
            state['status'] = 'WAIT_MAINREST_SMOKE'
        elif not c.read(W / 'DISPATCH_RELEASE.json').get('release'):
            state['status'] = 'WAIT_FULL_RELEASE'
    return state


b.refresh = refresh


def run():
    assert b.HOST in ('a100-1', 'a100-2', 'a100-3')
    b.N.mkdir(parents=True, exist_ok=True)
    with (b.N / 'queue.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        jobs = c.read(W / 'MANIFEST.json')['jobs']
        last_report = 0
        while True:
            states = {j['name']: refresh(j) for j in jobs}
            pending = [j for j in jobs if states[j['name']]['status'] == 'PENDING' and j['assigned_host'] == b.HOST]
            free = c.gpu_snapshot()['idle_gpu_indices'] if pending and b.admission.allow_new_work() else []
            for j in sorted(pending, key=lambda x: x['priority']):
                if not free:
                    break
                if b.launch(j, states[j['name']], free[0]):
                    free.pop(0)
            c.atomic(b.N / 'CURRENT.json', dict(utc=c.utc(), host=b.HOST, owner=c.identity(os.getpid()),
                     phase='RUNNING_OR_WAITING', jobs=states,
                     purpose='Five frozen models/core8 main_rest ep40–99; original core protocol; no training'))
            finished = all(s['status'] in ('COMPLETE', 'FAILED', 'PAUSED_BY_USER') for s in states.values())
            if b.HOST == 'a100-3' and (time.time() - last_report > 180 or finished):
                try:
                    report.collect()
                except Exception:
                    c.atomic(W / 'REPORT_ERROR.json', dict(utc=c.utc(), error=traceback.format_exc()))
                last_report = time.time()
            if finished:
                c.atomic(b.N / 'ALL_TERMINAL.json', dict(utc=c.utc(), jobs=states))
                return
            time.sleep(20)


b.run = run
if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--run', action='store_true')
    p.add_argument('--supervise', action='store_true')
    a = p.parse_args()
    b.supervise() if a.supervise else run()
