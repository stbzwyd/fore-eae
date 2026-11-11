"""Finite historical50 scope and owned-process cutoff; no model/eval changes."""
import argparse
import datetime as dt
import fcntl
import functools
import hashlib
import json
import os
from pathlib import Path
import signal
import socket
import time

H = Path(__file__).resolve().parent
E = H.parents[1]
W = E / 'validation/scaleup50_reuse_20261110'
DEADLINE_UTC = '2026-11-13T04:00:00+00:00'
DEADLINE = dt.datetime.fromisoformat(DEADLINE_UTC).timestamp()
SCOPE = W / 'deadline_20261111/SCOPE.json'


def read(path):
    try:
        return json.loads(Path(path).read_text())
    except FileNotFoundError:
        return {}


def atomic(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + f'.{os.getpid()}.{time.time_ns()}.tmp')
    tmp.write_text(json.dumps(value, indent=2) + '\n')
    tmp.replace(path)


def utc():
    return dt.datetime.now(dt.timezone.utc).isoformat()


def expired(now=None):
    return (time.time() if now is None else now) >= DEADLINE


@functools.lru_cache(maxsize=1)
def scope():
    s = read(SCOPE)
    assert s['deadline_utc'] == DEADLINE_UTC and len(s['jobs']) == 100
    assert s['models'] == ['expanded_bn', 'expanded_plain'] and s['scenes_per_task'] == 20
    return s


def paused():
    return read(W/'pause_20261111/PAUSE.json').get('status') == 'PAUSED_BY_USER'


def allow_new(job, now=None):
    if paused():
        return False
    if expired(now) or (W/'deadline_20261111/CLOSED.json').exists():
        return False
    registered = scope()['jobs'].get(job['name'])
    if not registered:
        return False
    descriptor = Path(registered['descriptor'])
    return (job.get('task') == registered['task'] and job.get('model') == registered['model']
            and job.get('checkpoint') == registered['checkpoint']
            and hashlib.sha256(descriptor.read_bytes()).hexdigest() == registered['descriptor_sha256'])


def check_launch(descriptor):
    """Run before a policy process is created, including direct/restarted launchers."""
    if not allow_new(descriptor):
        if expired():
            atomic(W/'jobs'/descriptor['name']/'TERMINAL.json', stopped(descriptor))
        raise SystemExit('Historical50 frozen scope or deadline rejects new GPU work')
    registered = read(Path(scope()['jobs'][descriptor['name']]['descriptor']))
    ignored = {'port_base', 'resume_existing_output'}
    assert {k:v for k,v in descriptor.items() if k not in ignored} == {
        k:v for k,v in registered.items() if k not in ignored}, 'Historical50 descriptor changed'


def stopped(job, **extra):
    return dict(status='STOPPED_BY_DEADLINE', utc=utc(), name=job['name'],
                deadline_utc=DEADLINE_UTC, scientific_failure=False,
                partial_results_retained=True, retry_allowed=False, **extra)


def gate_state(job, state):
    if state['status'] in ('COMPLETE', 'FAILED', 'STOPPED_BY_DEADLINE'):
        return state
    if expired() or (W/'deadline_20261111/CLOSED.json').exists():
        # The deadline watcher owns stopping active PID trees. No new/retry claims.
        return stopped(job, previous_status=state['status'])
    if not allow_new(job) and state['status'] != 'RUNNING':
        return dict(status='FROZEN_OUTSIDE_SCOPE', name=job['name'], scientific_failure=False)
    return state


def identity(pid):
    p = Path('/proc') / str(pid)
    fields = p.joinpath('stat').read_text().rsplit(')', 1)[1].split()
    return dict(pid=int(pid), start_ticks=int(fields[19]), ppid=int(fields[1]),
                uid=p.stat().st_uid, argv=p.joinpath('cmdline').read_bytes().decode().strip('\0').split('\0'))


def same_process(row):
    try:
        current = identity(row['pid'])
        return all(current[k] == row[k] for k in ('pid', 'start_ticks', 'uid', 'argv'))
    except (OSError, ValueError, IndexError):
        return False


def owned_tree(run, started):
    """Use the recorded durable runner as the root of an exact PID tree."""
    owner = started['owner']
    try:
        runner = identity(owner['pid'])
    except FileNotFoundError:
        runner = None
    if runner:
        assert runner['uid'] == os.getuid() and runner['start_ticks'] == owner['start_ticks']
        expected_runner = str(E/'training/scaleup_20261104/train_runner.py')
        assert expected_runner in runner['argv'] and str(run) in runner['argv']
    child_record = read(run/'TRAINER_PID.json')
    if not child_record:
        return [runner] if runner else []
    try:
        launcher = identity(child_record['pid'])
    except FileNotFoundError:
        return [runner] if runner else []
    assert launcher['uid'] == os.getuid()
    if runner:
        assert launcher['ppid'] == runner['pid']
    else:
        # A controller/runner can disappear without its durable launcher. Its
        # original process group and launch time prove ownership without PPID.
        assert os.getpgid(launcher['pid']) == owner['pid']
        boot = int(next(s.split()[1] for s in Path('/proc/stat').read_text().splitlines() if s.startswith('btime ')))
        start_epoch = boot + launcher['start_ticks']/os.sysconf('SC_CLK_TCK')
        assert -1 <= child_record['started_epoch'] - start_epoch <= 5
    assert launcher['argv'] == child_record['argv'] == started['command']
    assert str(H/'launch_job.py') in launcher['argv'] and str(run/'job.json') in launcher['argv']
    all_rows = []
    for p in Path('/proc').iterdir():
        if not p.name.isdigit():
            continue
        try:
            row = identity(int(p.name))
            if row['uid'] == os.getuid():
                all_rows.append(row)
        except (OSError, ValueError, IndexError):
            pass
    tree = ([runner] if runner else []) + [launcher]
    known = {r['pid'] for r in tree}
    while True:
        added = [r for r in all_rows if r['ppid'] in known and r['pid'] not in known]
        if not added:
            break
        tree.extend(added)
        known.update(r['pid'] for r in added)
    return tree


def signal_exact(row, sig):
    if not same_process(row):
        return False
    os.kill(row['pid'], sig)
    return True


def stop_run(run, started):
    tree = owned_tree(run, started)
    if not tree:
        return dict(status='ALREADY_EXITED', signalled=[])
    if len(tree) == 1 and not (run/'EXIT.json').exists():
        # Let a just-forked launcher publish its PID; it also rejects the deadline.
        time.sleep(0.2)
        tree = owned_tree(run, started)
    sent = []
    launcher = next((r for r in tree if str(H/'launch_job.py') in r['argv']), None)
    if launcher and signal_exact(launcher, signal.SIGTERM):
        sent.append(dict(pid=launcher['pid'], signal='SIGTERM'))
    # All launchers are signalled before a common cleanup wait in enforce(), so
    # eight jobs do not turn a 35-second cleanup grace into eight serial waits.
    return dict(status='OWNED_TREE_STOP_REQUESTED', verified_tree=tree, signalled=sent)


def result_snapshot(job):
    """Report complete tasks only; a partly finished task is never scored as 0."""
    descriptor = read(Path(job['descriptor']))
    expected = {s['episode']:s['seed'] for s in descriptor['scene_panel']['scenes']}
    rows = []
    for ep, seed in expected.items():
        path = Path(descriptor['out'])/'episodes'/job['task']/f'episode{ep:03d}'/'result.json'
        if not path.exists() or path.stat().st_mtime > DEADLINE:
            continue
        row = read(path)
        if (row.get('complete') and row.get('checkpoint') == job['checkpoint']
                and row.get('execute_steps') == 50 and row.get('seed') == seed
                and row.get('registration_sha256') == job['descriptor_sha256']):
            rows.append(dict(episode=ep, seed=seed, success=bool(row['success']), path=str(path)))
    return dict(name=job['name'], model=job['model'], task=job['task'],
                complete=len(rows) == 20, episodes=len(rows), expected=20,
                successes=sum(r['success'] for r in rows), rows=rows)


def cutoff_report(jobs):
    rows = [result_snapshot(j) for j in jobs]
    by_model = {m:{r['task']:r for r in rows if r['model'] == m} for m in scope()['models']}
    paired = sorted(t for t in by_model['expanded_plain']
                    if all(by_model[m][t]['complete'] for m in by_model))
    summaries = {m:dict(successes=sum(by_model[m][t]['successes'] for t in paired),
                       episodes=20*len(paired)) for m in by_model}
    return dict(utc=utc(), deadline_utc=DEADLINE_UTC, task_count=len(paired),
                paired_complete_tasks=paired, paired=summaries,
                difference_bn_minus_plain_pp=(100*(summaries['expanded_bn']['successes']-
                    summaries['expanded_plain']['successes'])/(20*len(paired)) if paired else None),
                rows=rows, rule='Only tasks with both models complete 20 frozen scenes by deadline; partial/single-sided tasks separate')


def enforce(host):
    assert expired(), 'Never stop a job before the deadline'
    frozen = scope()
    atomic(W/'deadline_20261111/CLOSED.json', dict(status='CLOSED_BY_DEADLINE', utc=utc(),
        deadline_utc=DEADLINE_UTC, jobs=100, no_resume=True))
    stops, errors = [], []
    for name, job in frozen['jobs'].items():
        directory = W/'jobs'/name
        terminal = read(directory/'TERMINAL.json')
        snapshot = result_snapshot(job)
        if terminal.get('status') not in ('COMPLETE', 'FAILED', 'STOPPED_BY_DEADLINE'):
            final = (dict(status='COMPLETE', utc=utc(), summary=snapshot,
                          completed_before_deadline=True, deadline_utc=DEADLINE_UTC)
                     if snapshot['complete'] else stopped(job, snapshot=snapshot))
            atomic(directory/'TERMINAL.json', final)
        for run in sorted(directory.glob('attempt*')):
            started = read(run/'STARTED.json')
            if (started.get('host') != host or (run/'DEADLINE_STOP.json').exists()
                    or (run/'EXIT.json').exists()):
                continue
            try:
                receipt = stop_run(run, started)
                stops.append(dict(name=name, run=str(run), **receipt))
            except (OSError, AssertionError, ValueError, KeyError) as exc:
                errors.append(dict(name=name, run=str(run), error=repr(exc)))
    # The launcher finally stops policy/SIM; identities captured before SIGTERM
    # cover reparented or stubborn children too. Only exact verified PIDs signal.
    until = time.monotonic() + 35
    while any(same_process(r) for s in stops for r in s.get('verified_tree', [])) and time.monotonic() < until:
        time.sleep(0.2)
    for receipt in stops:
        for row in reversed(receipt.get('verified_tree', [])):
            if signal_exact(row, signal.SIGKILL):
                receipt['signalled'].append(dict(pid=row['pid'], signal='SIGKILL'))
        receipt['remaining'] = [r for r in receipt.get('verified_tree', []) if same_process(r)]
        if receipt['remaining']:
            errors.append(dict(name=receipt['name'], error='Owned PID still exiting; retry identity check'))
        else:
            receipt['status'] = 'OWNED_TREE_STOPPED' if receipt.get('verified_tree') else 'ALREADY_EXITED'
            atomic(Path(receipt['run'])/'DEADLINE_STOP.json', dict(utc=utc(), deadline_utc=DEADLINE_UTC, **receipt))
    atomic(W/'deadline_20261111/CUTOFF_REPORT.json', cutoff_report(list(frozen['jobs'].values())))
    return dict(stops=stops, errors=errors)


def watch():
    if paused():
        return
    host = 'a100-' + socket.gethostname().rsplit('-', 1)[1]
    assert host in ('a100-1', 'a100-2', 'a100-3')
    out = W/'deadline_20261111/nodes'/host
    out.mkdir(parents=True, exist_ok=True)
    with (out/'watch.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        scope()
        while True:
            if paused():
                return
            result = {}
            try:
                if expired():
                    result = enforce(host)
                atomic(out/'CURRENT.json', dict(utc=utc(), owner=identity(os.getpid()), host=host,
                    deadline_utc=DEADLINE_UTC, phase='CLOSED' if expired() else 'WATCHING_DEADLINE',
                    gpu_signals_before_deadline=0, **result))
                if expired() and not result.get('errors'):
                    return
            except Exception as exc:
                atomic(out/'CURRENT.json', dict(utc=utc(), owner=identity(os.getpid()), host=host,
                    deadline_utc=DEADLINE_UTC, phase='WATCH_ERROR_RETRY', error=repr(exc)))
            time.sleep(min(10, max(0.05, DEADLINE-time.time())) if not expired() else 10)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--watch', action='store_true', required=True)
    p.parse_args()
    watch()
