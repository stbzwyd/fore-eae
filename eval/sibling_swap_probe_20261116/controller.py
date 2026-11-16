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
W = E / 'validation/sibling_swap_probe_20261116'
s = importlib.util.spec_from_file_location('mainrest_base', E / 'eval/coverage_20261109/controller.py')
b = importlib.util.module_from_spec(s)
s.loader.exec_module(b)
b.W = W
b.N = W / 'nodes' / b.HOST
b.HERE = H
b.__file__ = str(H / 'controller.py')
c = b.c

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
        elif j.get('kind')=='probe' and not all((W/'inputs'/t/'COMPLETE.json').exists() or c.read(W/'jobs'/('siblings_collect_'+t)/'TERMINAL.json').get('status')=='FAILED' for t in c.read(W/'PANEL.json')['tasks']):
            state['status']='WAIT_EXPERT_INPUTS'
        elif not c.read(W / 'DISPATCH_RELEASE.json').get('release'):
            state['status'] = 'WAIT_FULL_RELEASE'
    return state


b.refresh = refresh


def run():
    assert b.HOST in ('a100-1', 'a100-2', 'a100-3')
    b.N.mkdir(parents=True, exist_ok=True)
    with (b.N / 'queue.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        jobs = c.read(W / 'ACTIVE_MANIFEST.json')['jobs']
        last_report = 0
        while True:
            jobs = c.read(W / 'ACTIVE_MANIFEST.json')['jobs']
            states = {j['name']: refresh(j) for j in jobs}
            pending = [j for j in jobs if states[j['name']]['status'] == 'PENDING' and j['assigned_host'] == b.HOST]
            free = [g for g in c.gpu_snapshot()['idle_gpu_indices'] if g >= 6] if pending and b.admission.allow_new_work() else []
            for j in sorted(pending, key=lambda x: x['priority']):
                if not free:
                    break
                if b.launch(j, states[j['name']], free[0]):
                    free.pop(0)
            c.atomic(b.N / 'CURRENT.json', dict(utc=c.utc(), host=b.HOST, owner=c.identity(os.getpid()),
                     phase='RUNNING_OR_WAITING', jobs=states,
                     purpose='User selected historical50 declines, three models, one noise repeat; no training'))
            finished = all(s['status'] in ('COMPLETE', 'FAILED', 'PAUSED_BY_USER') for s in states.values())
            if b.HOST == 'a100-1' and (time.time() - last_report > 180 or finished):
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
