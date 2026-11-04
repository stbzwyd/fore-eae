"""One authenticated host request: ensure its CPU dispatcher and return status."""
import argparse
import fcntl
import os
from pathlib import Path
import subprocess
import sys
import time

import common as c


def command():
    key = c.host_key()
    if key in {'a100-1', 'a100-2'}:
        return ['/usr/bin/python3', '-u', '-B', str(c.HERE/'a100_node.py'), '--supervise']
    if key in {'h20-1', 'h20-2', 'h20-3', 'h20-4'}:
        argv = ['/usr/bin/python3', '-u', '-B', str(c.HERE/'h20_dispatch.py'), '--supervise', '--host-key', key]
        if key == 'h20-4':
            registry = str(c.root().parents[1]/'validation/scaleup_20261104_early_h20/DEPLOY_MODELS.json')
            argv += ['--early-models', registry, '--hard-models', registry]
        return argv
    return None  # A100-3's live eight-card pipeline owns allocation.


def ensure():
    runtime = c.runtime(); runtime.mkdir(parents=True, exist_ok=True)
    with (runtime/'ensure.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        argv = command()
        if argv is None:
            return dict(status='MANAGED_BY_EXISTING_A1003_PIPELINE')
        if c.host_key() in {'h20-1', 'h20-2'} and c.read(runtime/'ENV_READY.json').get('status') != 'PASS':
            return dict(status='WAIT_SHARED_SIM_ENVIRONMENT', receipt=str(runtime/'ENV_READY.json'))
        if (runtime/'PAUSE.json').exists():
            return dict(status='PAUSED_NEW_ALLOCATIONS')
        previous = c.read(runtime/'STARTED.json')
        if c.alive(previous.get('owner', {})):
            return dict(status='ALREADY_RUNNING', start=previous)
        current = c.read(runtime/'CURRENT.json')
        supervisor = c.read(runtime/'SUPERVISOR.json')
        for candidate in (supervisor, current if current.get('phase') == 'RESIDENT' else {}):
            if c.alive(candidate.get('owner', {})):
                return dict(status='ADOPTED_EXISTING_DISPATCHER', owner=candidate['owner'])
        if not Path(argv[3]).exists():
            return dict(status='WAIT_SOURCE_DEPLOYMENT', missing=argv[3])
        log = runtime/f'supervisor_launch_{time.time_ns()}.log'
        with log.open('x') as stream:
            child = subprocess.Popen(argv, cwd=c.E, stdin=subprocess.DEVNULL, stdout=stream,
                stderr=subprocess.STDOUT, start_new_session=True)
        start = dict(owner=c.identity(child.pid), command=argv, log=str(log), utc=c.utc())
        c.atomic(runtime/'STARTED.json', start)
        return dict(status='STARTED_CPU_DISPATCHER', start=start)


def main():
    import json
    parser = argparse.ArgumentParser(); parser.add_argument('--ensure', action='store_true')
    args = parser.parse_args()
    decision = ensure() if args.ensure else dict(status='READ_ONLY')
    runtime = c.runtime()
    snapshot = c.gpu_snapshot()
    value = dict(utc=c.utc(), host_key=c.host_key(), ensure=decision, gpu=snapshot,
        current=c.read(runtime/'CURRENT.json'), supervisor=c.read(runtime/'SUPERVISOR.json'))
    if args.ensure:
        c.atomic(runtime/'HOST_SNAPSHOT.json', value)
    print(json.dumps(value, ensure_ascii=False))


if __name__ == '__main__':
    main()
