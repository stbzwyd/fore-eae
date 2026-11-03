"""One operator-triggered retry after route recovery; no core edits or login."""
import argparse
import fcntl
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

HERE = Path(__file__).resolve().parent
HANDOFF = HERE / 'handoff.py'
KEY = 'obj14_full_9000'


def read(path):
    return json.loads(path.read_text()) if path.exists() else None


def current(record, mode):
    if not record:
        return None
    p = Path('/proc', str(record['pid']))
    try:
        stat = p.joinpath('stat').read_text().rsplit(')', 1)[1].split()
        argv = p.joinpath('cmdline').read_bytes().decode().split('\0')[:-1]
    except FileNotFoundError:
        return None
    if stat[0] == 'Z' or int(stat[19]) != record['start_ticks']:
        return None
    # A process may exit between reading stat and cmdline. An exiting
    # user process has no command to signal, even before /proc disappears.
    if not argv:
        return None
    if str(HANDOFF) not in argv or argv[-1] != mode:
        raise RuntimeError('Recorded PID has an unexpected command; no signal sent')
    return record['pid']


def child_commands(pid):
    if pid is None:
        return []
    result = []
    pending = [pid]
    while pending:
        parent = pending.pop()
        p = Path('/proc', str(parent))
        try:
            result.append(p.joinpath('cmdline').read_bytes().decode())
            pending.extend(map(int, p.joinpath('task', str(parent), 'children').read_text().split()))
        except FileNotFoundError:
            pass
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('mode', choices=['inspect', 'restart'])
    args = parser.parse_args()
    supervisor = read(HERE / 'SUPERVISOR.json') or {}
    records = [('supervise', supervisor.get('owner')), ('watch', supervisor.get('child'))]
    snapshot = dict(state=read(HERE / 'STATE.json'), supervisor=supervisor,
                    failed=read(HERE / 'failed' / (KEY + '.json')),
                    completed=read(HERE / 'completed' / (KEY + '.json')),
                    live={mode: current(record, mode) for mode, record in records})
    if args.mode == 'inspect':
        print(json.dumps(snapshot, indent=2)); return
    with (HERE / 'resume_full9000.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if snapshot['completed']:
            print(json.dumps(dict(status='ALREADY_COMPLETE', snapshot=snapshot))); return
        if not snapshot['failed']:
            raise RuntimeError('No active full9000 failure; inspect before another restart')
        spec = importlib.util.spec_from_file_location('craft_tuning_retry', HANDOFF)
        module = importlib.util.module_from_spec(spec); spec.loader.exec_module(module)
        module.verify_package()  # Existing CPU_ACCEPTANCE SHA contract; source unchanged.
        event = read(module.event_path(KEY)); module.validate_event(KEY, event)
        # One read-only request through the existing route; failure aborts here.
        ping = module.transport.remote(dict(action='ping'))
        paused = []
        try:
            # Freeze only recorded transport PIDs to close the put/start race.
            for mode, record in records:
                pid = current(record, mode)
                if pid is not None:
                    os.kill(pid, signal.SIGSTOP); paused.append((mode, record))
            commands = child_commands(current(supervisor.get('child'), 'watch'))
            if any('"action":"put"' in c or '"action": "put"' in c for c in commands):
                raise RuntimeError('A chunk put is active; resumed original processes, no retry marker changed')
            for mode, record in paused:
                if current(record, mode) is not None:
                    os.kill(record['pid'], signal.SIGTERM)
                    os.kill(record['pid'], signal.SIGCONT)
            deadline = time.monotonic() + 15
            while any(current(record, mode) is not None for mode, record in paused):
                if time.monotonic() > deadline:
                    raise RuntimeError('Transport PID did not exit; no forced kill or marker change')
                time.sleep(.2)
        finally:
            for mode, record in paused:
                if current(record, mode) is not None:
                    os.kill(record['pid'], signal.SIGCONT)
        # Locks prove no replacement watcher/supervisor appeared during shutdown.
        with (HERE / 'watch.lock').open('a') as wl, (HERE / 'supervisor.lock').open('a') as sl:
            for handle in (wl, sl): fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
            attempt = HERE / 'recovery' / (KEY + '_' + str(time.time_ns()))
            attempt.mkdir(parents=True)
            failure = HERE / 'failed' / (KEY + '.json')
            failure_sha = hashlib.sha256(failure.read_bytes()).hexdigest()
            for name in ('STATE.json', 'SUPERVISOR.json'):
                path = HERE / name
                if path.exists(): (attempt / name).write_bytes(path.read_bytes())
            failure.rename(attempt / 'ORIGINAL_FAILED.json')
            receipt = dict(status='PREPARED_RETRY', utc=module.utc(), key=KEY,
                original_failure=str(attempt / 'ORIGINAL_FAILED.json'), original_failure_sha256=failure_sha,
                previous=snapshot, existing_route_ping=ping, core_source_sha256=read(HERE/'CPU_ACCEPTANCE.json')['source_sha256'],
                reason='Clear active failure and restart watcher to refresh its in-memory failed set. Existing 256MiB status SHA checks reuse complete chunks.')
            module.atomic(attempt / 'RECEIPT.json', receipt)
            module.atomic(HERE / 'STATE.json', dict(status='RETRY_REQUESTED_AFTER_CHANNEL_RECOVERY',
                          key=KEY, utc=module.utc(), recovery_receipt=str(attempt / 'RECEIPT.json')))
        with (attempt / 'supervisor.log').open('xb') as log:
            child = subprocess.Popen([sys.executable, '-u', '-B', str(HANDOFF), 'supervise'],
                stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
        module.atomic(attempt / 'STARTED.json', dict(status='RESTARTED', utc=module.utc(),
                      owner=module.identity(child.pid), receipt=str(attempt / 'RECEIPT.json')))
        print(json.dumps(dict(status='RESTARTED', pid=child.pid, attempt=str(attempt))))


if __name__ == '__main__':
    main()
