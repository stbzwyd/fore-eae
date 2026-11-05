"""Collect a frozen list of private CF scene attempts with the existing expert.

Default is a CPU-only plan. --execute launches --sims-per-gpu (default one)
simulation processes per selected GPU. No successful-seed replacement, no edits to old code, no training. Results
include original steps, feasible CF steps, infeasible variants and scene errors.
"""
from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import json
import os
import queue
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
DEFAULT = ROOT / "validation/scaleup_20261104/TRAIN_DATA_MANIFEST.json"


def short_scratch(identity):
    """NVRTC rejects long TMPDIR names; keep real project storage and isolation."""
    path = ROOT / "tmp/sim" / hashlib.sha256(str(identity).encode()).hexdigest()[:12]
    path.mkdir(parents=True, exist_ok=True)
    return path


def read(path):
    return json.loads(Path(path).read_text())


def atomic(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + f".{os.getpid()}.tmp")
    tmp.write_text(json.dumps(value, indent=2) + "\n")
    tmp.replace(path)


def terminal(root, scene):
    folder = root / scene["task"] / f"episode{scene['episode']:03d}"
    return (folder / "result.json").exists() or (folder / "execution_error.json").exists()


def worker(args, manifest):
    # Reuse the unchanged simulation implementation. Only its scene source is
    # replaced; neither official evaluation panels nor accepted-seed selection
    # enter this campaign.
    sys.path.insert(0, str(ROOT / "eval"))
    import cf_expert
    import eae_run

    output = Path(manifest["results_path"])
    original_atomic = eae_run.atomic
    suffix = args.worker_episodes.replace(',', '_') if args.worker_episodes else 'all'
    def task_atomic(path, value):
        path = Path(path)
        if path == output / "worker0.json":
            path = output / f"worker_{args.worker_task}_{suffix}.json"
        return original_atomic(path, value)
    eae_run.atomic = task_atomic
    selected = set(map(int, args.worker_episodes.split(','))) if args.worker_episodes else None
    fixed = [s for s in manifest["scene_attempts"]
             if s["task"] == args.worker_task and (selected is None or s['episode'] in selected)
             and not terminal(output, s)]
    eae_run.scenes = lambda tasks, episodes, panel_dir: fixed
    cf_args = argparse.Namespace(
        name=manifest["campaign"] + "_" + args.worker_task + "_" + suffix,
        tasks=[args.worker_task], episodes=[s["episode"] for s in fixed],
        panel=None, out=output, stride=1, shard=0, num_shards=1,
    )
    cf_expert.worker(cf_args)


def lane_paths(output, gpu, lane, task, episodes):
    """Only one process uses each lane's persistent compilation cache at a time."""
    suffix = '_'.join(map(str, episodes)) if episodes is not None else 'all'
    name = f"gpu{gpu}_lane{lane}"
    return (output / "runtime" / name / task / suffix,
            output / "runtime" / "gpu_cache" / name,
            output / "logs" / name / f"{task}_{suffix}.log")


def task_run(task, gpu, manifest, manifest_path, episodes=None, lane=0):
    sys.path.insert(0, str(ROOT / "eval"))
    import eae_launch

    output = Path(manifest["results_path"])
    scenes = [s for s in manifest["scene_attempts"] if s["task"] == task
              and (episodes is None or s['episode'] in episodes)]
    suffix = '_'.join(map(str, episodes)) if episodes is not None else 'all'
    env = eae_launch.sim_environment(eae_launch.clean_environment(), gpu)
    cache, shared_cache, log_path = lane_paths(output, gpu, lane, task, episodes)
    cache.mkdir(parents=True, exist_ok=True)
    # Concurrent lanes never share writable scratch, compilation, font or CUDA
    # caches. Reuse a cache only within a serial lane across its fixed chunks.
    for name in ("numba", "matplotlib", "cuda", "xdg", "torch"):
        (shared_cache / name).mkdir(parents=True, exist_ok=True)
    scratch = short_scratch(cache)
    env.update(TMPDIR=str(scratch), NUMBA_CACHE_DIR=str(shared_cache / "numba"),
               TMP=str(scratch), TEMP=str(scratch),
               MPLCONFIGDIR=str(shared_cache / "matplotlib"),
               CUDA_CACHE_PATH=str(shared_cache / "cuda"),
               XDG_CACHE_HOME=str(shared_cache / "xdg"),
               TORCH_EXTENSIONS_DIR=str(shared_cache / "torch"))
    log_path.parent.mkdir(parents=True, exist_ok=True)
    attempts = []
    while True:
        pending = [s for s in scenes if not terminal(output, s)]
        if not pending:
            break
        command = [str(eae_launch.SIM), "-B", "-u", str(Path(__file__).resolve()),
                   "--manifest", str(manifest_path), "--worker-task", task]
        if episodes is not None:
            command += ['--worker-episodes', ','.join(map(str, episodes))]
        with log_path.open("a") as log:
            child = subprocess.Popen(command, cwd=ROOT / "eval", env=env,
                                     stdout=log, stderr=subprocess.STDOUT)
            atomic(cache / "ACTIVE.json", dict(pid=child.pid, gpu=gpu, lane=lane, task=task,
                   pending=len(pending), started_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())))
            code = child.wait()
        remaining = [s for s in scenes if not terminal(output, s)]
        attempts.append(dict(exit_code=code, before=len(pending), remaining=len(remaining)))
        atomic(cache / "STATUS.json", dict(task=task, gpu=gpu, lane=lane, attempts=attempts,
               terminal=len(scenes)-len(remaining), expected=len(scenes), updated_unix=time.time()))
        if len(remaining) >= len(pending):
            # Environment/import failure without a scene record: do not spin or
            # classify this as expert infeasibility. Other tasks may continue.
            return dict(task=task, gpu=gpu, lane=lane, episodes=episodes,
                        status="infrastructure_error", remaining=len(remaining), log=str(log_path))
        # cf_expert exits on an unexpected per-scene exception. Its preserved
        # execution_error.json makes that scene terminal; resume the others.
    scene_errors = sum((output/s["task"]/f"episode{s['episode']:03d}"/"execution_error.json").exists() for s in scenes)
    return dict(task=task, gpu=gpu, lane=lane, episodes=episodes,
                status="infrastructure_error" if scene_errors else "complete", expected=len(scenes),
                scene_errors=scene_errors, log=str(log_path))


def fixed_batches(manifest, tasks, chunk_scenes):
    assert chunk_scenes > 0
    assert len(tasks) == len(set(tasks)), "duplicate task would schedule a scene twice"
    scenes = manifest['scene_attempts']
    assert len({(s['task'], s['episode']) for s in scenes}) == len(scenes), "duplicate scene output"
    batches = []
    for task in tasks:
        episodes = [s['episode'] for s in scenes if s['task'] == task]
        batches.extend((task, episodes[i:i+chunk_scenes]) for i in range(0,len(episodes),chunk_scenes))
    return batches


def collect_batches(batches, gpus, sims_per_gpu, manifest, manifest_path, run_task=task_run):
    """A chunk is dequeued once; each lane runs its assigned chunks serially."""
    assert sims_per_gpu in (1, 2)
    pending = queue.Queue()
    for item in batches:
        pending.put(item)
    def gpu_lane(slot):
        gpu, lane = slot
        result = []
        while True:
            try: task, episodes = pending.get_nowait()
            except queue.Empty: return result
            try:
                result.append(run_task(task, gpu, manifest, manifest_path, episodes, lane=lane))
            except Exception as exc:
                result.append(dict(task=task, gpu=gpu, lane=lane, episodes=episodes,
                                   status="infrastructure_error", error=repr(exc)))
    lanes = [(gpu, lane) for gpu in gpus for lane in range(sims_per_gpu)]
    rows = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=len(lanes)) as pool:
        for group in pool.map(gpu_lane, lanes):
            rows.extend(group)
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=DEFAULT)
    parser.add_argument("--gpus", default="0")
    parser.add_argument("--sims-per-gpu", type=int, choices=(1, 2), default=1)
    parser.add_argument("--tasks", help="Optional frozen task subset, comma separated")
    parser.add_argument("--execute", action="store_true")
    parser.add_argument("--worker-task", help=argparse.SUPPRESS)
    parser.add_argument("--worker-episodes", help=argparse.SUPPRESS)
    parser.add_argument("--chunk-scenes", type=int, default=5)
    args = parser.parse_args()
    manifest = read(args.manifest)
    assert manifest["protocol"] == "private_cf_fixed_attempts_v1"
    assert all(s["seed"] >= 200000 for s in manifest["scene_attempts"])
    assert len({(s["task"],s["seed"]) for s in manifest["scene_attempts"]}) == len(manifest["scene_attempts"])
    if args.worker_task:
        return worker(args, manifest)
    tasks = args.tasks.split(",") if args.tasks else manifest["tasks"]
    assert set(tasks) <= set(manifest["tasks"])
    gpus = [int(x) for x in args.gpus.split(",")]
    assert gpus and len(set(gpus)) == len(gpus)
    batches = fixed_batches(manifest, tasks, args.chunk_scenes)
    plan = dict(campaign=manifest["campaign"], tasks=tasks, fixed_scene_attempts=sum(s["task"] in tasks for s in manifest["scene_attempts"]),
                gpus=gpus, one_sim_process_per_gpu=args.sims_per_gpu == 1,
                sims_per_gpu=args.sims_per_gpu, simulation_lanes=len(gpus)*args.sims_per_gpu,
                replaces_failed_seeds=False,
                output=manifest["results_path"], execute=args.execute,
                chunks=len(batches), chunk_scenes=args.chunk_scenes, dynamic_gpu_work_queue=True)
    print(json.dumps(plan, indent=2), flush=True)
    if not args.execute:
        return
    rows = collect_batches(batches, gpus, args.sims_per_gpu, manifest, args.manifest.resolve())
    atomic(Path(manifest["results_path"])/"COLLECTION_STATUS.json", dict(campaign=manifest["campaign"], tasks=rows,
           sims_per_gpu=args.sims_per_gpu, gpus=gpus,
           complete=all(r["status"] == "complete" for r in rows), completed_unix=time.time()))
    print(json.dumps(rows, indent=2), flush=True)


if __name__ == "__main__":
    main()
