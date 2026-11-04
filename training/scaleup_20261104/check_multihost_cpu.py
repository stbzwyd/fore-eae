"""CPU process tests for shared claims, inherited leases, finite retries and queue wiring."""
import argparse
import fcntl
import json
import multiprocessing
import os
from pathlib import Path
import subprocess
import sys
import time

import collect_cf_multihost as m
import queue_data_multihost as q


def fixture(root, count=20):
    root.mkdir(parents=True, exist_ok=False)
    manifest = dict(protocol='private_cf_fixed_attempts_v1', campaign='cpu_only',
                    tasks=['task_a', 'task_b'], results_path=str(root/'results'),
                    scene_attempts=[dict(task=task, episode=ep, seed=200000+ep)
                                    for task in ('task_a', 'task_b') for ep in range(count)])
    path = root/'manifest.json'
    path.write_text(json.dumps(manifest))
    campaign = m.Campaign(path)
    campaign.prepare()
    return campaign


class FakeRunner:
    def run(self, task, gpu, campaign, episodes, lane, attempt, claim_fd, gpu_fd, lane_fd):
        # Exclusive file per scene makes any duplicate execution a real failure.
        time.sleep(.01)
        for ep in episodes:
            folder = campaign.output/task/f'episode{ep:03d}'
            folder.mkdir(parents=True, exist_ok=True)
            with (folder/'executed_once.json').open('x') as f:
                json.dump(dict(pid=os.getpid(), gpu=gpu), f)
            m.atomic(folder/'result.json', dict(complete=True, rows=[]))
        return dict(status='complete', task=task, episodes=episodes)


def concurrent_collect(path, gpu):
    campaign = m.Campaign(path)
    campaign.prepare()
    with (campaign.pool/f'fake_gpu{gpu}.lock').open('a') as handle:
        fcntl.flock(handle, fcntl.LOCK_EX)
        rows = m.collect(campaign, campaign.manifest['tasks'], {gpu:handle}, 1,
                         None, True, FakeRunner(), poll_seconds=.01)
    m.atomic(campaign.pool/f'process{gpu}.json', dict(rows=rows))


def require_blocked(path):
    with Path(path).open('a') as handle:
        try:
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return
    raise AssertionError('Lock was released while its worker remained alive: '+str(path))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    checks = {}
    real = m.Campaign(m.DEFAULT)
    scenes = [(task, ep) for task, episodes in real.batches for ep in episodes]
    assert len(scenes) == len(set(scenes)) == 800 and len(real.batches) == 160
    checks['frozen_partition'] = dict(scenes=800, chunks=160, manifest_sha256=real.digest)

    campaign = fixture(args.output/'concurrency')
    ctx = multiprocessing.get_context('spawn')
    children = [ctx.Process(target=concurrent_collect, args=(campaign.manifest_path, gpu)) for gpu in range(4)]
    for child in children:
        child.start()
    for child in children:
        child.join(30)
        assert child.exitcode == 0, child.exitcode
    assert campaign.counts() == dict(expected=40, terminal=40, remaining=0)
    assert sum(len(m.read(p)['rows']) for p in campaign.pool.glob('process*.json')) == 8
    assert campaign.publish_complete()
    assert m.read(campaign.output/'COLLECTION_STATUS.json')['complete'] is True
    checks['four_process_shared_claims'] = dict(chunks=8, unique_scenes=40, duplicates=0)

    c = fixture(args.output/'orphan', count=5)
    task, episodes = c.batches[0]
    claim = c.claim(task, episodes)
    gpu = (c.pool/'fake_gpu.lock').open('a')
    lane = (c.pool/'fake_lane.lock').open('a')
    fcntl.flock(gpu, fcntl.LOCK_EX)
    fcntl.flock(lane, fcntl.LOCK_EX)
    attempt = c.pool/'proxy_attempt'
    attempt.mkdir()
    runner = m.OriginalRunner('cpu-host')
    runner.context.attempt = attempt
    runner.context.fds = (claim.fileno(), gpu.fileno(), lane.fileno())
    ready, release = c.pool/'worker_ready', c.pool/'worker_release'
    script = (
        'import os,sys,time; from pathlib import Path; '
        '[os.fstat(int(fd)) for fd in sys.argv[3:]]; '
        'Path(sys.argv[1]).write_text("ready"); '
        '\nwhile not Path(sys.argv[2]).exists(): time.sleep(.01)\n'
    )
    worker = runner.popen([sys.executable, '-B', '-c', script, str(ready), str(release),
                           *map(str, runner.context.fds)])
    try:
        deadline = time.monotonic()+10
        while not ready.exists() and time.monotonic() < deadline:
            time.sleep(.01)
        assert ready.exists()
        # Closing every controller-side handle models controller death.
        paths = [Path(os.readlink(f'/proc/self/fd/{fd}')) for fd in runner.context.fds]
        claim.close();gpu.close();lane.close()
        for path in paths:
            require_blocked(path)
        assert c.claim(task, episodes) is None
        release.write_text('release')
        worker.wait(timeout=10)
        recovered = c.claim(task, episodes)
        assert recovered is not None
        recovered.close()
    finally:
        release.touch(exist_ok=True)
        worker.wait(timeout=10)
    checks['real_subprocess_keeps_claim_gpu_lane_after_parent_close'] = True

    c = fixture(args.output/'limited', count=10)
    with (c.pool/'fake_gpu.lock').open('a') as handle:
        rows = m.collect(c, c.manifest['tasks'], {0:handle}, 2, 1, False, FakeRunner())
    assert len(rows) == 1 and c.counts()['terminal'] == 5
    assert not c.publish_complete() and not (c.output/'COLLECTION_STATUS.json').exists()
    checks['max_one_chunk_and_no_false_global_success'] = True

    class EnvFailure:
        def run(self, *args):
            return dict(status='infrastructure_error', error='ModuleNotFoundError: synthetic environment failure')
    c = fixture(args.output/'retry', count=5)
    task, episodes = c.batches[0]
    with c.claim(task, episodes) as claim, (c.pool/'gpu').open('a') as gpu, (c.pool/'lane').open('a') as lane:
        row = m.run_claim(c, task, episodes, 0, 0, 'cpu-host', claim, gpu, lane, EnvFailure())
        assert len(row['attempts']) == 4 and c.attempt_slots(task, episodes) == 0
    # A controller restart cannot reset the global retry budget.
    again = m.Campaign(c.manifest_path)
    assert again.attempt_slots(task, episodes) == 0
    checks['global_environment_retry_cap_survives_restart'] = 4

    class OneBadTask(FakeRunner):
        def run(self, task, *args):
            if task == 'task_a':
                return dict(status='infrastructure_error', error='synthetic non-environment error')
            return super().run(task, *args)
    c = fixture(args.output/'one_failure', count=5)
    with (c.pool/'gpu').open('a') as handle:
        rows = m.collect(c, c.manifest['tasks'], {0:handle}, 1, None, True, OneBadTask(), poll_seconds=.01)
    assert len(rows) == 2 and sorted(r['status'] for r in rows) == ['complete', 'failed']
    assert c.counts()['terminal'] == 5
    assert c.attempt_slots(*c.batches[0]) == 0
    checks['non_environment_failure_preserved_other_task_runs'] = True

    # Occupied hardware is skipped without a CUDA import or a real GPU query.
    previous = m.gpu_lock_path
    m.gpu_lock_path = lambda host, gpu: args.output/'gpu_fixtures'/host/f'gpu{gpu}.lock'
    try:
        assert m.acquire_gpu('test-host-a', 0, {}, idle_check=lambda gpu: False) is None
        first = m.acquire_gpu('test-host-a', 0, {}, idle_check=lambda gpu: True)
        assert first is not None
        assert m.acquire_gpu('test-host-a', 0, {}, idle_check=lambda gpu: True) is None
        second = m.acquire_gpu('test-host-b', 0, {}, idle_check=lambda gpu: True)
        assert second is not None
        inherited = {m.gpu_lock_path('test-host-a', 0).resolve():first.fileno()}
        adopted = m.acquire_gpu('test-host-a', 0, inherited, idle_check=lambda gpu: True)
        assert adopted is not None
        adopted.close();first.close();second.close()
    finally:
        m.gpu_lock_path = previous
    checks['host_gpu_locks_busy_card_skip_and_inherited_lease'] = True

    a, b = m.OriginalRunner('host-a'), m.OriginalRunner('host-b')
    a.context.attempt = args.output/'cache_a'
    b.context.attempt = args.output/'cache_b'
    assert a.paths(c.output, 0, 0, 'task', [0])[1] != b.paths(c.output, 0, 0, 'task', [0])[1]
    checks['host_cache_isolation'] = True
    wrapped = q.configure()
    native = m.load_collector()  # Confirm the collector file is still independently importable.
    assert native.__file__.endswith('collect_cf.py')
    assert wrapped.__file__ == str(Path(q.__file__).resolve())
    spec = __import__('importlib.util', fromlist=['util']).spec_from_file_location('plain_queue', m.HERE/'queue_data.py')
    plain = __import__('importlib.util', fromlist=['util']).module_from_spec(spec)
    spec.loader.exec_module(plain)
    for (label, command), (oldlabel, oldcommand) in zip(wrapped.STAGES, plain.STAGES):
        assert label == oldlabel
        if label == 'cf':
            expected = [str(m.HERE/'collect_cf_multihost.py') if v == str(m.HERE/'collect_cf.py') else v for v in oldcommand]
            assert command == expected+['--wait-for-peers']
        else:
            assert command == oldcommand
    assert wrapped.RUNTIME == plain.RUNTIME and wrapped.PRIOR == plain.PRIOR
    checks['only_cf_stage_changes_runtime_and_prior_preserved'] = True
    result = dict(status='PASS', gpu_launched=False, checks=checks, utc=m.utc())
    m.atomic(args.output/'CPU_CHECK.json', result)
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
