"""Night admission checks without GPU, remote access, or process signals."""
import importlib.util
import json
import os
from pathlib import Path
from types import SimpleNamespace
import time
from unittest.mock import patch

import h20_dispatch as d
import controller_r2 as native

HERE = Path(__file__).resolve().parent
ROOT = HERE/'cpu_checks'/('night_'+str(time.time_ns()))
ROOT.mkdir(parents=True)
spec = importlib.util.spec_from_file_location('night_launch_check', d.CRAFT/'launch_h204_r2.py')
launcher = importlib.util.module_from_spec(spec); spec.loader.exec_module(launcher)
OPEN = dict(allowed=True, reason='CPU_NIGHT_WINDOW')
CLOSED = dict(allowed=False, reason='CPU_DAYTIME', next_open_beijing='2026-11-05T22:00:00+08:00')
checks = []


def check(name, fn):
    fn(); checks.append(dict(name=name, status='PASS'))


def closed_pool():
    with patch.object(d.gpu_admission, 'decision', return_value=CLOSED), \
         patch.object(d.gpu_admission, 'allow_new_work', return_value=False), \
         patch.object(d, 'ARGS', SimpleNamespace(host_key='h20-4')), \
         patch.object(d, 'POOL', ROOT/'closed_pool'), \
         patch.object(d, 'ORIGINAL_ACQUIRE', side_effect=AssertionError('Daytime GPU lease attempted')):
        assert d.pool_priority()[0] == 'WAIT_NIGHT_WINDOW'
        assert d.host_acquire(0) is None
        assert d.acquire(0) is None


def close_after_native_lease():
    handle = (ROOT/'close_after_lease.lock').open('a')
    with patch.object(d, 'ARGS', SimpleNamespace(host_key='h20-4')), \
         patch.object(d.gpu_admission, 'allow_new_work', side_effect=[True, False]), \
         patch.object(d, 'ORIGINAL_ACQUIRE', return_value=[handle]):
        assert d.host_acquire(0) is None and handle.closed


def closed_craft_resources():
    original = (native.jobs_and_phase2, native.reconcile, native.resources)
    state = {}
    try:
        with patch.object(d.gpu_admission, 'decision', return_value=CLOSED), \
             patch.object(native, 'resources', side_effect=AssertionError('Daytime GPU scan/lease attempted')), \
             patch.object(native, 'run', side_effect=lambda: native.resources(state)):
            assert d.run_craft() == []
            assert state['pool_allocation_window']['allowed'] is False
    finally:
        native.jobs_and_phase2, native.reconcile, native.resources = original


def launch_wait_has_no_lease():
    root = ROOT/'waiting_launcher'
    wait = root/'attempt/WAIT_NIGHT_WINDOW.json'
    def asleep(seconds):
        assert seconds == 20
        assert not list(root.glob('validation/**/gpu*.lock'))
        assert json.loads(wait.read_text())['gpu_locks_held'] is False
    with patch.object(launcher, 'ROOT', root), \
         patch.object(launcher.gpu_admission, 'decision', side_effect=[CLOSED, OPEN]), \
         patch.object(launcher.gpu_admission, 'allow_new_work', return_value=True), \
         patch.object(launcher.time, 'sleep', side_effect=asleep):
        handles = launcher.acquire_in_window([0], wait)
        assert len(handles) == 2 and all(not h.closed for h in handles)
        for h in handles: h.close()


def launch_boundary_releases_lease():
    root = ROOT/'boundary_launcher'
    wait = root/'attempt/WAIT_NIGHT_WINDOW.json'
    def asleep(seconds):
        paths = list(root.glob('validation/**/gpu*.lock'))
        assert len(paths) == 2
        for path in paths:
            with path.open('a') as f:
                launcher.fcntl.flock(f, launcher.fcntl.LOCK_EX | launcher.fcntl.LOCK_NB)
    with patch.object(launcher, 'ROOT', root), \
         patch.object(launcher.gpu_admission, 'decision', side_effect=[OPEN, CLOSED, OPEN]), \
         patch.object(launcher.gpu_admission, 'allow_new_work', side_effect=[False, True]), \
         patch.object(launcher.time, 'sleep', side_effect=asleep):
        handles = launcher.acquire_in_window([0], wait)
        assert len(handles) == 2
        for h in handles: h.close()


def running_attempt_adopted_during_day():
    root = ROOT/'adopted'; attempt = root/'jobs/policy/attempt0'
    d.atomic(attempt/'STARTED.json', dict(pid=123, prior=True))
    d.atomic(attempt/'EXIT.json', dict(returncode=0))
    class Campaign(d.PoolMixin, d.base.Campaign):
        component = 'early'
        def __init__(self): self.runtime = root
    with patch.object(d, 'POOL', ROOT/'adopt_pool'), \
         patch.object(d, 'ARGS', SimpleNamespace(host_key='h20-4')), \
         patch.object(d.gpu_admission, 'decision', return_value=CLOSED), \
         patch.object(d.gpu_admission, 'allow_new_work', return_value=False), \
         patch.object(d.base, 'child_alive', side_effect=[True, False]), \
         patch.object(d.base, 'acquire', side_effect=AssertionError('Existing job acquired another GPU')):
        result = Campaign().one_attempt(dict(name='policy', command=[]))
        assert result['status'] == 'COMPLETE'
        assert (attempt/'TERMINAL.json').exists()


check('closed_window_blocks_pool_without_gpu_calls', closed_pool)
check('08_boundary_releases_new_native_gpu_lease', close_after_native_lease)
check('native_craft_resource_selection_is_gated', closed_craft_resources)
check('native_launcher_waits_without_holding_gpu_locks', launch_wait_has_no_lease)
check('native_launcher_releases_locks_if_window_closes', launch_boundary_releases_lease)
check('existing_attempt_adopted_in_daytime_without_failure', running_attempt_adopted_during_day)
result = dict(status='PASS', utc=d.utc(), checks=checks, check_count=len(checks),
              gpu_started=False, remote_operations=False, fixtures=str(ROOT))
d.atomic(HERE/'H20_NIGHT_CPU_CHECK.json', result)
print(json.dumps(result, indent=2))
