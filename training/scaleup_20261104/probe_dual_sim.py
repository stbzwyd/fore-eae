"""Non-blocking 1-vs-2 simulation lane probe; CPU plan unless --execute.

The owning queue starts this only after AUX03 ends and holds its GPU locks.
An error, changed result or <10% speedup selects one lane, then data collection
continues. Probe outputs are separate from training data and are all retained.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import os
from pathlib import Path
import re
import signal
import subprocess
import sys
import time
import traceback

import collect_cf

ROOT = collect_cf.ROOT
DEFAULT_OUT = ROOT / "validation/scaleup_20261104/dual_sim_probe"
DEFAULT_TASKS = "click_alarmclock,move_stapler_pad,handover_block"
FATAL = re.compile(r"DeviceLost|VK_ERROR_DEVICE_LOST|CUDA_ERROR_OUT_OF_MEMORY|out of memory", re.I)


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def select_scenes(manifest, tasks):
    assert len(tasks) == len(set(tasks)) == 3, "select exactly three distinct existing tasks"
    scenes = []
    for task in tasks:
        fixed = sorted((s for s in manifest['scene_attempts'] if s['task'] == task),
                       key=lambda s: (s['episode'], s['seed']))
        assert len(fixed) >= 2, f"two fixed private scenes missing: {task}"
        scenes.extend(copy.deepcopy(fixed[:2]))
    assert all(s['seed'] >= 200000 for s in scenes)
    assert len({(s['task'], s['episode']) for s in scenes}) == len(scenes)
    assert len({(s['task'], s['seed']) for s in scenes}) == len(scenes)
    return scenes


def run_command(command, log, env, timeout_s, heartbeat):
    """Timeout kills only this probe command's new process group, never other jobs."""
    started = time.monotonic()
    with Path(log).open('a') as output:
        proc = subprocess.Popen(command, cwd=ROOT / 'eval', env=env, stdout=output,
                                stderr=subprocess.STDOUT, start_new_session=True)
        while proc.poll() is None:
            collect_cf.atomic(heartbeat, dict(pid=proc.pid, command=command,
                elapsed_s=time.monotonic()-started, updated_unix=time.time()))
            if time.monotonic()-started > timeout_s:
                os.killpg(proc.pid, signal.SIGTERM)
                try:
                    proc.wait(timeout=20)
                except subprocess.TimeoutExpired:
                    os.killpg(proc.pid, signal.SIGKILL)
                    proc.wait()
                raise TimeoutError(f"probe command timed out after {timeout_s}s; see {log}")
            time.sleep(5)
        if proc.returncode:
            raise RuntimeError(f"probe command exited {proc.returncode}; see {log}")
    return time.monotonic()-started


def result_labels(result_root, scenes):
    """Compare exact saved success/feasibility labels, excluding runtime metadata."""
    rows = []
    for scene in scenes:
        folder = result_root / scene['task'] / f"episode{scene['episode']:03d}"
        if (folder / 'execution_error.json').exists():
            raise RuntimeError(f"scene execution error: {folder / 'execution_error.json'}")
        result = collect_cf.read(folder / 'result.json')
        assert result.get('complete'), f"incomplete scene: {folder}"
        assert all(result[key] == scene[key] for key in ('task', 'episode', 'seed'))
        row_keys = [(r['step'], r['variant']) for r in result.get('rows', [])]
        assert len(set(row_keys)) == len(row_keys), f"duplicate variant: {folder}"
        labels = []
        for row in sorted(result.get('rows', []), key=lambda r: (r['step'], r['variant'])):
            if row.get('label') == 'error' or row.get('result') == 'error':
                raise RuntimeError(f"variant execution error: {folder}, {row['step']}/{row['variant']}")
            labels.append({key: row.get(key) for key in (
                'step', 'variant', 'kind', 'caption', 'label', 'result', 'plan_success')})
        rows.append(dict(task=scene['task'], episode=scene['episode'], seed=scene['seed'],
                         skipped=result.get('skipped'), success=result.get('success'), labels=labels))
    return rows


def fatal_logs(folder):
    failures = []
    for path in sorted(folder.rglob('*.log')):
        with path.open(errors='replace') as stream:
            for line in stream:
                if FATAL.search(line):
                    failures.append(dict(path=str(path), line=line.strip()[:600]))
                    break
    return failures


def run_arm(args, manifest, scenes, run_root, sims):
    sys.path.insert(0, str(ROOT / 'eval'))
    import eae_launch
    arm_root = run_root / f'sims{ sims }'
    arm_root.mkdir()
    spec = copy.deepcopy(manifest)
    spec.update(campaign=f"{manifest['campaign']}_probe_sims{sims}",
                tasks=args.tasks.split(','), scene_attempts=scenes,
                results_path=str(arm_root / 'results'), probe_only=True)
    manifest_path = arm_root / 'MANIFEST.json'
    collect_cf.atomic(manifest_path, spec)
    env = eae_launch.clean_environment()
    command = [sys.executable, '-B', '-u', str(Path(collect_cf.__file__).resolve()),
               '--manifest', str(manifest_path), '--gpus', args.gpus,
               '--sims-per-gpu', str(sims), '--chunk-scenes', '1', '--execute']
    elapsed = run_command(command, arm_root / 'collect.log', env, args.timeout_s,
                          run_root / 'PROGRESS.json')
    results = Path(spec['results_path'])
    status = collect_cf.read(results / 'COLLECTION_STATUS.json')
    if not status.get('complete'):
        raise RuntimeError(f"collection incomplete: {results / 'COLLECTION_STATUS.json'}")
    failures = fatal_logs(arm_root)
    if failures:
        collect_cf.atomic(arm_root / 'RESOURCE_FAILURES.json', failures)
        raise RuntimeError(f"DeviceLost/OOM: {arm_root / 'RESOURCE_FAILURES.json'}")
    labels = result_labels(results, scenes)
    collect_cf.atomic(arm_root / 'SUCCESS_LABELS.json', labels)
    pack = arm_root / 'packed'
    # Use the existing packer, including its feasibility/hover checks and state order.
    pack_env = eae_launch.sim_environment(env, args.gpus.split(',')[0])
    pack_seconds = run_command([str(eae_launch.SIM), '-B', '-u',
        str(ROOT / 'training/build_cf_demos.py'), '--out', str(pack), str(results)],
        arm_root / 'pack.log', pack_env, args.timeout_s, run_root / 'PROGRESS.json')
    summary = collect_cf.read(pack / 'summary.json')
    assert summary['segments'] > 0 and summary['frames'] > 0, "empty probe pack"
    assert not summary.get('problems'), f"packing problems: {summary.get('problems')}"
    receipt = dict(sims_per_gpu=sims, scenes=len(scenes), labels=labels,
                   collection_seconds=elapsed, seconds_per_scene=elapsed/len(scenes),
                   pack_seconds=pack_seconds, segments=summary['segments'],
                   frames=summary['frames'], state_sha256=sha(pack / 'state.npy'),
                   results=str(results), pack=str(pack), resource_failures=failures)
    collect_cf.atomic(arm_root / 'ARM_RESULT.json', receipt)
    return receipt


def decide(one, two, min_speedup=1.10):
    equal = dict(success_labels=one['labels'] == two['labels'],
                 segments=one['segments'] == two['segments'],
                 state_sha256=one['state_sha256'] == two['state_sha256'])
    speedup = one['collection_seconds'] / two['collection_seconds']
    reasons = [f"{key} differ" for key, ok in equal.items() if not ok]
    if speedup < min_speedup:
        reasons.append(f"speedup {speedup:.4f} below {min_speedup:.2f}")
    if one.get('resource_failures') or two.get('resource_failures'):
        reasons.append('DeviceLost/OOM')
    return dict(complete=True, selected_sims_per_gpu=1 if reasons else 2,
                status='fallback_one' if reasons else 'selected_two',
                reason='; '.join(reasons) if reasons else 'identical outputs and measured throughput gain',
                equality=equal, speedup=speedup, minimum_speedup=min_speedup)


def execute_probe(args, manifest, scenes, arm_runner=run_arm):
    """Errors are recorded as a completed fallback, not a training/data gate."""
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    selection = out / 'SELECTION.json'
    if selection.exists():
        return collect_cf.read(selection)
    run_root = out / f"attempt_{time.strftime('%Y%m%dT%H%M%SZ', time.gmtime())}_{os.getpid()}"
    run_root.mkdir()
    collect_cf.atomic(run_root / 'SCENES.json', scenes)
    arms = []
    try:
        for sims in (1, 2):
            arms.append(arm_runner(args, manifest, scenes, run_root, sims))
        result = decide(*arms, args.min_speedup)
    except Exception as exc:
        trace = traceback.format_exc()
        (run_root / 'ERROR.txt').write_text(trace)
        result = dict(complete=True, status='fallback_one', selected_sims_per_gpu=1,
                      reason=f"{type(exc).__name__}: {exc}", error_file=str(run_root / 'ERROR.txt'))
    result.update(gpus=args.gpus, run=str(run_root), scene_count=len(scenes),
                  source_manifest=str(args.manifest.resolve()), source_manifest_sha256=sha(args.manifest),
                  arms=arms, finished_unix=time.time(),
                  scope='CF collection only; push_pairs unchanged; no training gate')
    collect_cf.atomic(run_root / 'RESULT.json', result)
    collect_cf.atomic(selection, result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest', type=Path, default=collect_cf.DEFAULT)
    parser.add_argument('--out', type=Path, default=DEFAULT_OUT)
    parser.add_argument('--gpus', default='0,1')
    parser.add_argument('--tasks', default=DEFAULT_TASKS)
    parser.add_argument('--min-speedup', type=float, default=1.10)
    parser.add_argument('--timeout-s', type=int, default=7200)
    parser.add_argument('--execute', action='store_true')
    args = parser.parse_args()
    gpus = [int(g) for g in args.gpus.split(',')]
    assert len(gpus) == len(set(gpus)) == 2, 'probe uses exactly two GPUs'
    assert args.min_speedup > 1 and args.timeout_s > 0
    manifest = collect_cf.read(args.manifest)
    scenes = select_scenes(manifest, args.tasks.split(','))
    if not args.execute:
        print(json.dumps(dict(execute=False, scenes=scenes, gpus=gpus,
            lanes_per_gpu=[1, 2], chunk_scenes=1, minimum_speedup=args.min_speedup,
            selection=str(args.out / 'SELECTION.json'),
            prerequisite='queue waits AUX03 complete and owns GPU locks'), indent=2))
        return
    print(json.dumps(execute_probe(args, manifest, scenes), indent=2), flush=True)


if __name__ == '__main__':
    main()
