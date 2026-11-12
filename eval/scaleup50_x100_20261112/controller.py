"""Finite x100 queue; old queue stays paused, priority and GPU locks are shared."""
import argparse
import fcntl
import importlib.util
import os
import time
import traceback
from protocol import E, H, W, read, summarize, immutable_descriptor
import guard
import report

spec = importlib.util.spec_from_file_location('hist100_base', E / 'eval/coverage_20261109/controller.py')
b = importlib.util.module_from_spec(spec)
spec.loader.exec_module(b)
b.W = W
b.N = W / 'nodes' / b.HOST
b.HERE = H
b.__file__ = str(H / 'controller.py')
c = b.c


def checkpoint_ready(job):
    from pathlib import Path
    cp = Path(job['checkpoint'])
    return (cp / 'params/_METADATA').is_file() and (cp / '_CHECKPOINT_METADATA').is_file() and (cp / 'assets').is_dir()


b.checkpoint_ready = checkpoint_ready
base_refresh = b.refresh
priority_cache = dict(mainrest=None, local_first20_pending=False, released=False, selection_rule=False)


def refresh(job):
    state = base_refresh(job)
    if state['status'] == 'PENDING':
        if not priority_cache['released']:
            state['status'] = 'HELD_FOR_RELEASE'
        elif priority_cache['mainrest']:
            state['status'] = 'WAIT_MAINREST_PRIORITY'
        elif job['stage'] == 'confirm80' and not priority_cache['selection_rule']:
            state['status'] = 'WAIT_FROZEN_SELECTION_RULE'
        elif job['stage'] == 'confirm80' and priority_cache['local_first20_pending']:
            state['status'] = 'WAIT_FIRST20_LOCAL_PRIORITY'
    return state


b.refresh = refresh


def run():
    assert b.HOST in ('a100-1', 'a100-2', 'a100-3')
    b.N.mkdir(parents=True, exist_ok=True)
    with (b.N / 'queue.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        jobs = read(W / 'MANIFEST.json')['jobs']
        last_report = 0
        while True:
            priority_cache['released'] = guard.released()
            priority_cache['selection_rule'] = guard.confirmation_ready()
            priority_cache['mainrest'] = guard.mainrest_blockers(b.HOST, b.dispatch_policy.phase)
            priority_cache['local_first20_pending'] = any(
                base_refresh(job)['status'] == 'PENDING' for job in jobs
                if job['stage'] == 'first20' and b.dispatch_policy.target_host(job) == b.HOST)
            states = {job['name']: refresh(job) for job in jobs}
            # Final80 may run in parallel; report keeps its outcomes unread until selection freezes.
            first20_done = all(states[j['name']]['status'] == 'COMPLETE' for j in jobs if j['stage'] == 'first20')
            finished = all(s['status'] in ('COMPLETE', 'FAILED', 'PAUSED_BY_USER') for s in states.values())
            if b.HOST == 'a100-3' and (time.time() - last_report > 300 or finished or (first20_done and not read(W / 'SCREENING_SELECTION.json'))):
                try:
                    report.collect()
                except Exception:
                    c.atomic(W / 'REPORT_ERROR.json', dict(utc=c.utc(), error=traceback.format_exc()))
                last_report = time.time()
            pending = [j for j in jobs if states[j['name']]['status'] == 'PENDING' and b.dispatch_policy.target_host(j) == b.HOST]
            free = c.gpu_snapshot()['idle_gpu_indices'] if pending and b.admission.allow_new_work() else []
            for job in sorted(pending, key=lambda j: j['priority']):
                if not free:
                    break
                if b.launch(job, states[job['name']], free[0]):
                    free.pop(0)
            c.atomic(b.N / 'CURRENT.json', dict(utc=c.utc(), host=b.HOST, owner=c.identity(os.getpid()),
                phase='RUNNING_OR_WAITING', jobs=states, no_old_deadline=True,
                mainrest_blockers=priority_cache['mainrest']))
            if finished:
                c.atomic(b.N / 'ALL_TERMINAL.json', dict(utc=c.utc(), jobs=states,
                    reason='Complete/terminal queue'))
                return
            time.sleep(20)


b.run = run
if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--run', action='store_true')
    parser.add_argument('--supervise', action='store_true')
    args = parser.parse_args()
    b.supervise() if args.supervise else run()
