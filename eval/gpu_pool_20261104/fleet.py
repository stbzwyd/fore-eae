"""Unified A100/H20 fleet watch; reuses existing authenticated channels only.

Host-local dispatchers survive connection loss. Remote calls are serialized and
bounded; no passwords, OTP, fresh SSH authentication, or busy-memory placeholders.
"""
import argparse
import datetime
import signal
import fcntl
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys
import time

import common as c
import admission

ROOT = c.E/'validation/gpu_pool_20261104/fleet'
ENDPOINTS = ['h20-4', 'h20-3', 'h20-1', 'h20-2', 'a100-1', 'a100-2', 'a100-3']
REMOTE = '/home/yandong.wang/.local/bin/fore-remote'


def inspect(key, ensure=True):
    argv = ['/usr/bin/python3', '-B', str(c.HERE/'host_control.py')]
    if ensure: argv.append('--ensure')
    if key == 'a100-3':
        command = argv
    else:
        if key in {'h20-1', 'h20-2'}:
            argv = ['bash', '/data/yandong.wang/workspace/fore/h20_shared_20261104/validation/gpu_pool_20261104/bootstrap/shared_namespace.sh', key, *argv]
        elif key.startswith('h20-'):
            argv = ['bash', '/data/yandong.wang/workspace/fore/h20_shared_20261104/validation/gpu_pool_20261104/bootstrap/legacy_namespace.sh', key, *argv]
        command = [REMOTE, key, '--purpose', 'status', '--command', shlex.join(argv)]
    try:
        result = subprocess.run(command, capture_output=True, text=True, timeout=35)
        if result.returncode:
            return dict(status='UNREACHABLE_OR_HOST_ERROR', utc=c.utc(), returncode=result.returncode,
                        stderr=result.stderr[-2500:], stdout=result.stdout[-1000:], new_authentication=False)
        return dict(status='OK', **json.loads(result.stdout))
    except (subprocess.TimeoutExpired, json.JSONDecodeError, OSError) as exc:
        return dict(status='UNREACHABLE_OR_HOST_ERROR', utc=c.utc(), error=repr(exc), new_authentication=False)


def record_idle_alerts(state):
    # Daytime idleness is requested behavior, not a failed scheduler.
    if not admission.allow_new_work():
        c.atomic(ROOT/'IDLE_PENDING.json', {})
        return
    prior = c.read(ROOT/'IDLE_PENDING.json'); seen = {}; now = time.time()
    for key, value in state['hosts'].items():
        if value.get('status') != 'OK' or not value.get('gpu', {}).get('idle_gpu_indices'): continue
        current = value.get('current', {}); phase = current.get('phase')
        pending = ((key in {'a100-1', 'a100-2'} and phase not in {'IDLE_APPROVED_CF_COMPLETE', 'PAUSED_NEW_ALLOCATIONS'})
                   or (key.startswith('h20-') and
                       (bool(current.get('ready_s43')) or not ({'early', 'hard'} if key == 'h20-4' else {'scenes'}).issubset(set(current.get('completed', [])))) and
                       value.get('ensure', {}).get('status') != 'PAUSED_NEW_ALLOCATIONS'))
        if not pending: continue
        old = prior.get(key, {}); first = old.get('first_seen_unix', now)
        row = dict(first_seen_unix=first, idle_gpus=value['gpu']['idle_gpu_indices'], alerted=old.get('alerted', False))
        if now-first >= 1800 and not row['alerted']:
            note = f"\n\n- {c.utc()} 空卡待工告警：{key} GPU {row['idle_gpus']} 连续30分钟有已批准队列待处理但未派工；节点phase={phase}，入口={value.get('ensure', {}).get('status')}。见 gpu_pool_20261104/fleet/STATUS.json。\n"
            lockpath = c.E/'validation/g4_weekend_monitor/progress.lock'
            lockpath.parent.mkdir(parents=True, exist_ok=True)
            with lockpath.open('a') as lock:
                fcntl.flock(lock, fcntl.LOCK_EX)
                with (c.E/'docs/G4_PROGRESS.md').open('a') as stream: stream.write(note)
            row['alerted'] = True
        seen[key] = row
    c.atomic(ROOT/'IDLE_PENDING.json', seen)


def once(ensure=True):
    state = dict(utc=c.utc(), owner=c.identity(os.getpid()), hosts={}, admission=admission.decision(),
                 policy='Real free cards, approved work only; retain existing training and paired comparison assignment')
    for key in ENDPOINTS:
        state['hosts'][key] = inspect(key, ensure)
        state['heartbeat_utc'] = c.utc()
        c.atomic(ROOT/'STATUS.json', state)
    record_idle_alerts(state)
    state['cycle_complete_utc'] = c.utc()
    state['idle_gpus'] = {key: value.get('gpu', {}).get('idle_gpu_indices', [])
                          for key, value in state['hosts'].items() if value['status'] == 'OK'}
    c.atomic(ROOT/'STATUS.json', state)
    return state


def run():
    if c.host_key() != 'a100-3':
        raise RuntimeError('The fleet monitor runs on A100-3; node workers run locally on their host')
    ROOT.mkdir(parents=True, exist_ok=True)
    with (ROOT/'fleet.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        while True:
            once(ensure=True)
            time.sleep(90)


def supervise():
    ROOT.mkdir(parents=True, exist_ok=True)
    with (ROOT/'supervisor.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        while True:
            previous = c.read(ROOT/'CONTROLLER.json')
            child = None
            if c.alive(previous.get('owner', {})):
                who = previous['owner']
            else:
                log = ROOT/f'fleet_{time.time_ns()}.log'
                with log.open('x') as stream:
                    child = subprocess.Popen([sys.executable, '-u', '-B', str(Path(__file__)), '--run'],
                        cwd=c.E, stdin=subprocess.DEVNULL, stdout=stream, stderr=subprocess.STDOUT, start_new_session=True)
                who = c.identity(child.pid)
                c.atomic(ROOT/'CONTROLLER.json', dict(owner=who, log=str(log), utc=c.utc()))
            born = time.time()
            while c.alive(who):
                if child is not None and child.poll() is not None: break
                c.atomic(ROOT/'SUPERVISOR.json', dict(status='RUNNING', utc=c.utc(),
                    owner=c.identity(os.getpid()), child=who))
                status = c.read(ROOT/'STATUS.json')
                stamp = status.get('heartbeat_utc', status.get('utc'))
                try: last = datetime.datetime.fromisoformat(stamp).timestamp()
                except (TypeError, ValueError): last = born
                if time.time()-max(last, born) > 1200:
                    if c.alive(who): os.kill(who['pid'], signal.SIGTERM)
                    c.atomic(ROOT/f'stale_{time.time_ns()}.json', dict(utc=c.utc(), owner=who, node_workers_preserved=True))
                    break
                time.sleep(20)
            if child is not None: child.poll()
            time.sleep(30)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(); parser.add_argument('--run', action='store_true')
    parser.add_argument('--supervise', action='store_true'); parser.add_argument('--once', action='store_true')
    parser.add_argument('--read-only', action='store_true'); args = parser.parse_args()
    if args.supervise: supervise()
    elif args.run: run()
    elif args.once:
        value = once(not args.read_only)
        print(json.dumps(dict(utc=value['utc'], idle=value['idle_gpus'],
            host_status={key: v['status'] for key, v in value['hosts'].items()}), indent=2))
    else:
        print(json.dumps(dict(status='PLAN_ONLY', hosts=ENDPOINTS, local_poll_seconds=15,
            remote_watch_seconds=90, no_gpu_started=True, all_seven_hosts_authorized=True), indent=2))
