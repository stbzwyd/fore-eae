"""CPU checks of allocation, readiness and durable scene boundaries; no GPU."""
import json
import os
from pathlib import Path
import threading
import time
from types import SimpleNamespace
from unittest.mock import patch
import subprocess
import sys

import h20_dispatch as dispatch
import scene_piece

HERE = Path(__file__).resolve().parent
ROOT = HERE/'cpu_checks'/str(time.time_ns())
ROOT.mkdir(parents=True)
checks = []


def check(name, fn):
    fn(); checks.append(dict(name=name, status='PASS'))


def scheduling():
    e0 = [dict(name=n, kind='e0') for n in dispatch.s43.E0]
    e1 = [dict(name=n, kind='e1') for n in dispatch.s43.E1]
    ordinary = dict(name='approved_aux', kind='e1')
    high, low = dispatch.select_craft([ordinary], {}, lambda x: True)
    assert high == [] and low == [ordinary]
    high, low = dispatch.select_craft(e0+e1+[ordinary], {}, lambda x: x['name'] != e0[-1]['name'])
    assert len(high) == 5 and all(j['kind'] == 'e0' for j in high)
    state = {j['name']: dict(status='RUNNING') for j in e0}
    high, low = dispatch.select_craft(e0+e1+[ordinary], state, lambda x: True)
    assert not high and low == [ordinary]  # spare cards need not wait for runs
    state = {j['name']: dict(status='COMPLETE') for j in e0}
    state[e0[0]['name']] = dict(status='FAILED')
    high, low = dispatch.select_craft(e0+e1+[ordinary], state, lambda x: True)
    assert len(high) == 3 and all(j['kind'] == 'e1' for j in high)


def readiness():
    cp = ROOT/'checkpoint'; (cp/'params').mkdir(parents=True)
    receipt = ROOT/'receipt.json'
    job = dict(checkpoint=str(cp), checkpoint_receipt=str(receipt))
    assert not dispatch.ready(job)
    (cp/'_CHECKPOINT_METADATA').write_text('{}'); (cp/'params/_METADATA').write_text('{}')
    dispatch.atomic(receipt, dict(status='PASS', verified=True))
    assert dispatch.ready(job)


def candidate_boundary():
    outputs = []
    generator = SimpleNamespace(read=lambda p, d: dict(next_index=7), atomic=lambda p, v: outputs.append((p, v)))
    scene_piece.install_boundary(generator, ROOT/'scenes', 'task')
    progress = ROOT/'scenes/runtime/task/progress.json'
    generator.atomic(progress, dict(next_index=7, technical_failures=['error']))
    assert len(outputs) == 1  # technical failure is not swallowed/yielded
    try: generator.atomic(progress, dict(next_index=8, accepted=['original_receipt']))
    except scene_piece.CandidatePersisted: pass
    else: raise AssertionError('Completed candidate must yield')
    assert outputs[-1][1]['accepted'] == ['original_receipt']


def claims():
    scene = dict(campaign='early', task='test', root=str(ROOT/'scene_root'))
    with patch.object(dispatch, 'POOL', ROOT/'pool'):
        handle = dispatch.scene_lock(scene)
        try:
            try: dispatch.scene_lock(scene)
            except BlockingIOError: pass
            else: raise AssertionError('Cross-node scene claims must be exclusive')
        finally: handle.close()
        native = Path(scene['root'])/'runtime/test/task.lock'; native.parent.mkdir(parents=True)
        with native.open('a') as lock:
            dispatch.fcntl.flock(lock, dispatch.fcntl.LOCK_EX | dispatch.fcntl.LOCK_NB)
            try: dispatch.scene_lock(scene)
            except BlockingIOError: pass
            else: raise AssertionError('Old original generator must also be protected')


def allocations():
    args = SimpleNamespace(host_key='h20-4', gpu_list=list(range(8)))
    with patch.object(dispatch, 'POOL', ROOT/'allocation_pool'), patch.object(dispatch, 'ARGS', args), \
         patch.object(dispatch, 'craft_pending', return_value=[]):
        p = dispatch.request_dir()/'request.json'
        dispatch.atomic(p, dict(owner=dispatch.base.identity(os.getpid()), phase='WAITING', rank=10, created_ns=1))
        dispatch.LOCAL.request = p
        opened = []
        def original(gpu):
            opened.append(gpu); return [(ROOT/f'gpu{gpu}.mock').open('a')]
        with patch.object(dispatch, 'ORIGINAL_ACQUIRE', side_effect=original):
            pause = dispatch.node_dir()/'PAUSE.json'; dispatch.atomic(pause, dict(reason='CPU check'))
            assert dispatch.pool_priority()[0] == 'PAUSED_NEW_ALLOCATIONS'
            assert dispatch.acquire(1) is None and not opened
            pause.replace(pause.with_name('PAUSE_TEST_DONE.json'))
            with patch.object(dispatch, 'craft_pending', return_value=['s43_ready']):
                assert dispatch.acquire(1) is None and not opened
            handles = dispatch.acquire(1)
            assert opened == [1] and dispatch.read(p)['phase'] == 'ALLOCATED'
            for h in handles: h.close()
            dispatch.pool_priority()  # native environment retry requeues
            assert dispatch.read(p)['phase'] == 'WAITING'
        dispatch.LOCAL.request = None


def executable_layer4_priority():
    args = SimpleNamespace(host_key='h20-4')
    with patch.object(dispatch,'SHARED',ROOT/'layer4'),patch.object(dispatch,'ARGS',args), \
         patch.object(dispatch,'POOL',ROOT/'layer4_pool'),patch.object(dispatch,'craft_pending',return_value=[]), \
         patch.object(dispatch,'pilot_training_pending',return_value=[]):
        path=dispatch.SHARED/'eval/blind_prompt_20261105/runtime/READY_PENDING.json'
        value=dict(machine='h20-4',utc=dispatch.utc(),ready=False,pending_jobs=1,eligible_jobs=['bound_original'],available_slots=1)
        assert not dispatch.layer4_pending()
        dispatch.atomic(path,value);assert not dispatch.layer4_pending()
        for delta in ({'ready':True,'pending_jobs':0},{'ready':True,'available_slots':0},
                      {'ready':True,'utc':'2000-01-01T00:00:00+00:00'}):
            dispatch.atomic(path,dict(value,**delta));assert not dispatch.layer4_pending()
        dispatch.atomic(path,dict(value,ready=True))
        assert dispatch.pool_priority()[0]=='WAIT_READY_LAYER4'
        with patch.object(dispatch,'pilot_training_pending',return_value=['WAIT_PILOT_FOUR_GPU_TRAINING']):
            assert dispatch.pool_priority()[0]=='WAIT_PILOT_FOUR_GPU_TRAINING'
        with patch.object(dispatch,'craft_pending',return_value=['s43_ready']):
            assert dispatch.pool_priority()==['s43_ready']
        with patch.object(dispatch,'ARGS',SimpleNamespace(host_key='h20-1')):
            assert not dispatch.layer4_pending()
        dispatch.LOCAL.request=dispatch.request_dir()/'request.json'
        try:
            with patch.object(dispatch,'host_acquire',side_effect=AssertionError('GPU acquisition must be bypassed')):
                assert dispatch.acquire(0) is None
        finally:
            dispatch.LOCAL.request=None


def eight_lanes():
    args = SimpleNamespace(host_key='h20-4', gpu_list=list(range(8)))
    class Campaign(dispatch.PoolMixin):
        def __init__(self): self.runtime=ROOT/'lanes'; self.failures=[]; self.peak=0; self.active=0; self.lock=threading.Lock(); self.all=threading.Event()
        def state(self, *a, **kw): pass
        def attempt(self, job):
            with self.lock:
                self.active += 1; self.peak=max(self.peak,self.active)
                if self.active == 8: self.all.set()
            assert self.all.wait(10)
            return dict(status='COMPLETE')
    c = Campaign()
    with patch.object(dispatch, 'ARGS', args): c.batch('eight_cards', [dict(name=str(i)) for i in range(8)])
    assert c.peak == 8 and len(dispatch.read(c.runtime/'eight_cards.json')['results']) == 8


def adopt_cpu_components():
    owner = dict(pid=12345, start_ticks=678)
    previous = dict(components=dict(early=dict(owner=owner)))
    args = SimpleNamespace(host_key='h20-4')
    argv = '\0'.join(['python3', str(Path(dispatch.__file__).resolve()), '--component', 'early', '--host-key', 'h20-4']).encode()
    with patch.object(dispatch, 'ARGS', args), patch.object(dispatch.base, 'alive', return_value=True), \
         patch.object(Path, 'read_bytes', return_value=argv):
        adopted = dispatch.adopt_components(previous, ['craft', 'early', 'hard'])
        assert set(adopted) == {'early'} and adopted['early'].poll() is None
        with patch.object(dispatch.base, 'alive', return_value=False), patch.object(dispatch, 'child_status', return_value=(None, 'COMPLETE')):
            assert adopted['early'].wait(timeout=0) == 0
    with patch.object(dispatch, 'ARGS', args), patch.object(dispatch.base, 'alive', return_value=True), \
         patch.object(Path, 'read_bytes', return_value=b'python3\0some_unrelated_program'):
        assert not dispatch.adopt_components(previous, ['early'])


def new_hosts_and_lock_scope():
    assert dispatch.HOSTS['h20-1'] == 'dsw-256308-'
    assert dispatch.HOSTS['h20-2'] == 'dsw-256309-'
    with patch.object(dispatch, 'POOL', ROOT/'host_pool'):
        one = dispatch.host_gpu_lock_dirs('h20-1', 'host1')
        two = dispatch.host_gpu_lock_dirs('h20-2', 'host2')
        assert len(one) == len(two) == 1 and one != two
        args = SimpleNamespace(host_key='h20-1')
        with patch.object(dispatch, 'ARGS', args), patch.object(dispatch.socket, 'gethostname', return_value='host1'):
            with patch.object(dispatch.subprocess, 'check_output', side_effect=['0, uuid0, 0\n', '']):
                handles = dispatch.host_acquire(0)
                assert handles
                for handle in handles: handle.close()
            with patch.object(dispatch.subprocess, 'check_output', side_effect=['0, uuid0, 0\n', 'uuid0, 999\n']):
                assert dispatch.host_acquire(0) is None
            with patch.object(dispatch.subprocess, 'check_output', side_effect=['0, uuid0, 512\n', '']):
                assert dispatch.host_acquire(0) is None


def configurable_source_and_shared():
    env = dict(os.environ, FORE_POOL_SOURCE_E=str(dispatch.E), FORE_POOL_SHARED_ROOT=str(ROOT/'shared_override'))
    output = subprocess.check_output([sys.executable, '-B', str(HERE/'h20_dispatch.py'), '--host-key', 'h20-2'], env=env, text=True)
    plan = json.loads(output)
    assert plan['host_key'] == 'h20-2' and plan['source_e'] == str(dispatch.E)
    assert plan['shared_root'] == str(ROOT/'shared_override')
    assert plan['runtime'].startswith(plan['shared_root']) and plan['host_scoped_gpu_locks']


def scene_waiters_expose_unclaimed_tasks():
    with patch.object(dispatch, 'ARGS', SimpleNamespace(gpu_list=list(range(8)))):
        pool = dispatch.PoolMixin()
        assert pool.lane_width([dict(name=f'scene_{i}') for i in range(24)], True) == 24
        assert pool.lane_width([dict(name=f'scene_{i}') for i in range(100)], True) == 64
        assert pool.lane_width([dict(name=f'policy_{i}') for i in range(24)], True) == 8
        assert pool.lane_width([dict(name='report')], False) == 1


# Existing allocation checks run at a fixed open-window clock.
with patch.object(dispatch.gpu_admission, 'allow_new_work', return_value=True), \
     patch.object(dispatch.gpu_admission, 'decision', return_value=dict(allowed=True, reason='CPU_OPEN_WINDOW')):
    check('ready_only_s43_priority_and_e0_before_e1', scheduling)
    check('missing_checkpoint_does_not_launch_policy', readiness)
    check('scene_yield_after_original_progress_not_on_technical_failure', candidate_boundary)
    check('shared_claim_protects_other_host_and_original_worker', claims)
    check('pause_and_ready_s43_win_environment_retry_requeues', allocations)
    check('fresh_executable_layer4_yields_to_four_card_training_and_never_blocks_for_unbound_or_stale', executable_layer4_priority)
    check('eight_gpu_lanes_without_two_card_cap', eight_lanes)
    check('surviving_cpu_components_adopted_without_duplicate_launch', adopt_cpu_components)
    check('h20_1_2_host_scoped_locks_and_actual_gpu_checks', new_hosts_and_lock_scope)
    check('configurable_source_e_and_shared_runtime_plan', configurable_source_and_shared)
    check('scene_cpu_waiters_not_limited_to_first_eight_tasks', scene_waiters_expose_unclaimed_tasks)
result = dict(status='PASS', checks=checks, check_count=len(checks), gpu_started=False,
              remote_operations=False, utc=dispatch.utc(), fixtures=str(ROOT))
dispatch.atomic(HERE/'CPU_CHECK.json', result)
print(json.dumps(result, indent=2))
