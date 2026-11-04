"""CPU-only checks for fixed-scene coverage, lane isolation and nonblocking fallback."""
from __future__ import annotations

import argparse
import collections
import copy
import json
from pathlib import Path
import tempfile
import threading
import time

import collect_cf
import probe_dual_sim as probe


def main():
    out = collect_cf.ROOT / 'validation/scaleup_20261104/dual_sim_probe'
    out.mkdir(parents=True, exist_ok=True)
    manifest = collect_cf.read(collect_cf.DEFAULT)
    checks = {}
    batches = collect_cf.fixed_batches(manifest, manifest['tasks'], 5)
    expected = {(s['task'], s['episode']) for s in manifest['scene_attempts']}
    for sims in (1, 2):
        lock = threading.Lock()
        active, peaks = collections.Counter(), collections.Counter()
        seen, paths = [], []
        def fake_run(task, gpu, spec, path, episodes, lane=0):
            with lock:
                active[gpu] += 1
                peaks[gpu] = max(peaks[gpu], active[gpu])
                seen.extend((task, ep) for ep in episodes)
                paths.append(collect_cf.lane_paths(out, gpu, lane, task, episodes))
            time.sleep(0.002)
            with lock:
                active[gpu] -= 1
            return dict(task=task, episodes=episodes, gpu=gpu, lane=lane, status='complete')
        rows = collect_cf.collect_batches(batches, [0, 1], sims, manifest,
                                          collect_cf.DEFAULT, run_task=fake_run)
        assert set(seen) == expected and len(seen) == len(expected)
        assert len(rows) == len(batches)
        assert all(peak <= sims for peak in peaks.values())
        assert all(peak == sims for peak in peaks.values())
        assert len(set(p[0] for p in paths)) == len(paths), 'scratch collision'
        assert len(set(p[2] for p in paths)) == len(paths), 'log collision'
        caches = {collect_cf.lane_paths(out, gpu, lane, 'task', [0])[1]
                  for gpu in (0, 1) for lane in range(sims)}
        assert len(caches) == 2*sims, 'cache collision across lanes'
        checks[f'coverage_lanes{sims}'] = dict(scenes=len(seen), batches=len(rows),
            peak_processes_per_gpu=dict(peaks), unique_caches=len(caches))
    try:
        collect_cf.fixed_batches(manifest, [manifest['tasks'][0]]*2, 1)
    except AssertionError:
        checks['duplicate_task_rejected'] = True
    else:
        raise AssertionError('duplicate task accepted')
    def failed_chunk(*args, **kwargs):
        raise RuntimeError('simulated launch failure')
    rows = collect_cf.collect_batches(batches[:3], [0, 1], 2, manifest,
                                      collect_cf.DEFAULT, run_task=failed_chunk)
    assert len(rows) == 3 and all(r['status'] == 'infrastructure_error' for r in rows)
    checks['chunk_failure_does_not_cancel_remaining_chunks'] = True
    scenes = probe.select_scenes(manifest, probe.DEFAULT_TASKS.split(','))
    assert len(scenes) == 6 and all(s['seed'] >= 200000 for s in scenes)
    assert scenes == probe.select_scenes(manifest, probe.DEFAULT_TASKS.split(','))
    checks['fixed_private_panel'] = scenes
    one = dict(labels=[dict(task='test', success=True)], segments=7,
               state_sha256='same-state-hash', collection_seconds=100.0,
               resource_failures=[])
    two = dict(one, collection_seconds=80.0)
    assert probe.decide(one, two)['selected_sims_per_gpu'] == 2
    for field, value in [('labels', []), ('segments', 8), ('state_sha256', 'different'),
                         ('collection_seconds', 99.0), ('resource_failures', ['DeviceLost'])]:
        changed = dict(two, **{field: value})
        assert probe.decide(one, changed)['selected_sims_per_gpu'] == 1
        checks[f'fallback_on_{field}'] = True
    # Exercise actual receipt writing and exception handling without a subprocess.
    # All fixtures are retained inside this experiment; no /tmp or GPU use.
    fixture = Path(tempfile.mkdtemp(prefix='cpu_fixture_', dir=out))
    args = argparse.Namespace(out=fixture, manifest=collect_cf.DEFAULT, gpus='0,1',
                              min_speedup=1.10)
    calls = []
    def failing_arm(args, manifest, scenes, run_root, sims):
        calls.append(sims)
        if sims == 2:
            raise RuntimeError('vk DeviceLost / cuRobo OOM simulated')
        return copy.deepcopy(one)
    result = probe.execute_probe(args, manifest, scenes, arm_runner=failing_arm)
    assert calls == [1, 2]
    assert result['complete'] and result['selected_sims_per_gpu'] == 1
    assert result['status'] == 'fallback_one' and Path(result['error_file']).exists()
    assert collect_cf.read(fixture / 'SELECTION.json')['selected_sims_per_gpu'] == 1
    # A queue/controller restart reuses the saved fallback instead of re-probing.
    again = probe.execute_probe(args, manifest, scenes, arm_runner=failing_arm)
    assert calls == [1, 2] and again['selected_sims_per_gpu'] == 1
    checks['failure_receipt_and_restart_resume'] = str(fixture / 'SELECTION.json')
    result = dict(status='PASS', gpu_launched=False, checks=checks,
                  checked_unix=time.time(),
                  source_sha256={p.name: probe.sha(p) for p in (
                      Path(collect_cf.__file__), Path(probe.__file__), Path(__file__))})
    collect_cf.atomic(out / 'CPU_CHECK.json', result)
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
