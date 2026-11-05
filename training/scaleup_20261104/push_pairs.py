"""Scale only the proved grasp-to-push recipe on 150 frozen private scenes.

Commands: prepare (CPU, after CF collection), collect (--execute required),
validate (CPU). This new campaign trains on episodes 0..49; the old campaign's
0..19 train / 20..29 validation/test definition remains untouched.
"""
from __future__ import annotations

import argparse
import collections
import concurrent.futures
import hashlib
import json
import os
from pathlib import Path
import queue
import subprocess
import sys
import time

from collect_cf import ROOT, DEFAULT, atomic, read, short_scratch

PUSH_TASKS = ("blocks_ranking_size", "handover_block", "move_can_pot")


def make_batches(plan, chunk_pairs=5):
    """Partition the frozen candidates; never add, replace or duplicate a pair."""
    if chunk_pairs < 1:
        raise ValueError("chunk_pairs must be positive")
    candidates = plan["candidates"]
    ids = [c["pair_id"] for c in candidates]
    if len(ids) != len(set(ids)):
        raise ValueError("Duplicate pair IDs in frozen plan")
    if any(c["task"] not in PUSH_TASKS or c["motion_type"] != "grasp_to_push"
           for c in candidates):
        raise ValueError("Unexpected task or motion type in push-only plan")
    batches = []
    for task in PUSH_TASKS:
        selected = [c["pair_id"] for c in candidates if c["task"] == task]
        batches.extend((task, selected[i:i+chunk_pairs])
                       for i in range(0, len(selected), chunk_pairs))
    return batches


def batch_label(task, pair_ids):
    return task + "_" + hashlib.sha256(json.dumps(pair_ids).encode()).hexdigest()[:16]


def contract_module():
    sys.path.insert(0, str(ROOT / "training"))
    import prepare_motion_pairs as contract
    # Process-local campaign configuration, never edits old source or records.
    contract.SPLITS = {"train": [0, 49], "validation": [50, 59],
                       "test": [60, 69], "reserve": [70, 79]}
    return contract


def paths(manifest):
    home = Path(manifest.get('push_data_path', ROOT / "training/scaleup_20261104/push_data"))
    return home, home / "plan.json", home / "validation.json"


def prepare(manifest):
    contract = contract_module()
    home, plan_path, _ = paths(manifest)
    if plan_path.exists():
        contract.verify_plan(read(plan_path))
        print(json.dumps(dict(status="EXISTS", path=str(plan_path))))
        return
    scenes = [s for s in manifest["scene_attempts"] if s["task"] in PUSH_TASKS]
    results = Path(manifest["results_path"])
    source_paths, coverage = [], []
    panel = home / "fixed_scene_index"
    for task in PUSH_TASKS:
        rows = []
        for scene in [s for s in scenes if s["task"] == task]:
            folder = results / task / f"episode{scene['episode']:03d}"
            result, error = folder / "result.json", folder / "execution_error.json"
            if not result.exists() and not error.exists():
                raise RuntimeError("Source scene still pending: " + str(folder))
            expert_ok = result.exists() and (folder / "expert.pkl").exists()
            rows.append(dict(seed=scene["seed"], expert_verified=expert_ok))
            coverage.append(dict(**scene, source_expert_available=expert_ok,
                                 status="await_candidate" if expert_ok else "source_failed",
                                 source=str(result if result.exists() else error)))
            if expert_ok:
                source_paths.append(result)
        atomic(panel / f"{task}.json", dict(task=task, protocol="fixed_private_seed_identity_v1",
               accepted=rows, accepted_field_is_legacy_index_only=True,
               selection="Frozen raw seed attempts; expert_verified is separate; no replacement."))
    if not source_paths:
        atomic(home / "COVERAGE.json", dict(expected_scenes=150, rows=coverage, candidates=0))
        raise RuntimeError("No source expert available; failures retained, no push pair generated")
    full = contract.make_plan(source_paths, panel, set(range(50)))
    first = {}
    for c in sorted(full["candidates"], key=lambda c: (c["task"], c["episode"], c["step"], c["alternative_index"])):
        if c["motion_type"] == "grasp_to_push":
            first.setdefault((c["task"],c["episode"]), c)
    selected = list(first.values())
    for row in coverage:
        c = first.get((row["task"],row["episode"]))
        if c:
            row.update(status="frozen_candidate", pair_id=c["pair_id"], step=c["step"])
        elif row["source_expert_available"]:
            row["status"] = "no_grasp_to_push_candidate"
    full.update(candidates=selected, campaign=manifest["campaign"],
                split_scope="New fixed private seeds 2000000..2000049 are train-only; old split unchanged.",
                selection="First grasp-to-push step per frozen task/seed, chosen before motion execution; no fallback on failure.")
    full["summary"] = dict(scenes=150, candidates=len(selected),
           status_counts=dict(collections.Counter(c["plan_status"] for c in selected)),
           split_counts=dict(collections.Counter(c["split"] for c in selected)),
           motion_counts=dict(collections.Counter(c["motion_type"] for c in selected)))
    contract.verify_plan(full)
    atomic(plan_path, full)
    atomic(home / "COVERAGE.json", dict(expected_scenes=150, rows=coverage, candidates=len(selected)))
    print(json.dumps(dict(path=str(plan_path), summary=full["summary"])))


def worker(args, manifest):
    sys.path.insert(0, str(ROOT / "eval"))
    import cf_motion_expert as motion
    home, plan_path, _ = paths(manifest)
    requested = (args.worker_pair_ids.split(",") if args.worker_pair_ids else
                 [c["pair_id"] for c in read(plan_path)["candidates"] if c["task"] == args.worker_task])
    all_ids = {c["pair_id"] for c in read(plan_path)["candidates"] if c["task"] == args.worker_task}
    if not requested or len(requested) != len(set(requested)) or not set(requested) <= all_ids:
        raise ValueError("Worker pair IDs do not match frozen plan")
    selected = motion.load_plan(plan_path, None, "grasp_to_push", {args.worker_task},
                                all_ids-set(requested), None)
    collection = home / "collection" / args.worker_task
    collection.mkdir(parents=True, exist_ok=True)
    label = batch_label(args.worker_task, requested)
    runtime = home / "runtime" / label
    runtime.mkdir(parents=True, exist_ok=True)
    attempt = str(time.time_ns())
    # RobotwinBackend creates log_dir itself; a unique path supports retries
    # and multiple chunks of one task without changing the old backend.
    backend = None
    completed = 0
    for item in selected:
        destination = collection / item["candidate"]["pair_id"]
        if (destination / "pair_result.json").exists():
            completed += 1
            continue
        if destination.exists():
            raise RuntimeError("Partial pair requires explicit review, preserved at " + str(destination))
        if backend is None:
            backend = motion.RobotwinBackend(runtime / ("sim_logs_" + attempt))
        receipt = motion.collect_pair(item, backend, destination)
        completed += 1
        atomic(runtime / ("progress_" + attempt + ".json"), dict(task=args.worker_task, completed=completed,
               expected=len(selected), last_pair_id=receipt["pair_id"], updated_unix=time.time()))
    print(json.dumps(dict(task=args.worker_task, complete=True, pairs=completed)))


def collect(args, manifest):
    home, plan_path, _ = paths(manifest)
    if not plan_path.exists():
        raise RuntimeError("Run prepare after source CF collection first")
    gpus = [int(x) for x in args.gpus.split(",")]
    assert gpus and len(gpus) == len(set(gpus))
    plan = read(plan_path)
    batches = make_batches(plan, args.chunk_pairs)
    print(json.dumps(dict(tasks=PUSH_TASKS, gpus=gpus, execute=args.execute,
                         candidates=len(plan["candidates"]), chunks=len(batches),
                         chunk_pairs=args.chunk_pairs, dynamic_gpu_work_queue=True)))
    if not args.execute:
        return
    sys.path.insert(0, str(ROOT / "eval"))
    import eae_launch
    pending = queue.Queue()
    for item in batches:
        pending.put(item)
    def lane(gpu):
        rows = []
        while True:
            try:
                task, pair_ids = pending.get_nowait()
            except queue.Empty:
                return rows
            label = batch_label(task, pair_ids)
            runtime = home / "runtime" / label
            runtime.mkdir(parents=True, exist_ok=True)
            attempt = str(time.time_ns())
            log = home / "logs" / f"{label}_{attempt}.log"
            log.parent.mkdir(parents=True, exist_ok=True)
            command = [str(eae_launch.SIM), "-B", "-u", str(Path(__file__).resolve()), "collect",
                       "--manifest", str(args.manifest.resolve()), "--worker-task", task,
                       "--worker-pair-ids", ",".join(pair_ids)]
            env = eae_launch.sim_environment(eae_launch.clean_environment(), gpu)
            shared_cache = home / "runtime" / "gpu_cache" / str(gpu)
            for name in ("numba", "matplotlib"):
                (shared_cache / name).mkdir(parents=True, exist_ok=True)
            scratch = short_scratch(runtime / ("tmp_" + attempt))
            env.update(TMPDIR=str(scratch), TMP=str(scratch), TEMP=str(scratch),
                       NUMBA_CACHE_DIR=str(shared_cache / "numba"),
                       MPLCONFIGDIR=str(shared_cache / "matplotlib"))
            with log.open("a") as stream:
                child = subprocess.Popen(command, cwd=ROOT / "eval", env=env,
                                         stdout=stream, stderr=subprocess.STDOUT)
                atomic(runtime/("started_" + attempt + ".json"), dict(pid=child.pid, gpu=gpu,
                       pair_ids=pair_ids, started_unix=time.time()))
                rows.append(dict(task=task, pair_ids=pair_ids, gpu=gpu, exit_code=child.wait(), log=str(log)))
    rows = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=len(gpus)) as pool:
        for group in pool.map(lane, gpus):
            rows.extend(group)
    atomic(home / "COLLECTION_STATUS.json", dict(tasks=rows, complete=all(r["exit_code"]==0 for r in rows)))
    print(json.dumps(rows))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("prepare", "collect", "validate"))
    parser.add_argument("--manifest", type=Path, default=DEFAULT)
    parser.add_argument("--gpus", default="0")
    parser.add_argument("--execute", action="store_true")
    parser.add_argument("--worker-task", help=argparse.SUPPRESS)
    parser.add_argument("--worker-pair-ids", help=argparse.SUPPRESS)
    parser.add_argument("--chunk-pairs", type=int, default=5)
    args = parser.parse_args()
    manifest = read(args.manifest)
    if args.worker_task:
        return worker(args, manifest)
    if args.command == "prepare":
        return prepare(manifest)
    if args.command == "collect":
        return collect(args, manifest)
    contract = contract_module()
    home, plan_path, validation_path = paths(manifest)
    plan = read(plan_path)
    contract.verify_plan(plan)
    validation = contract.validate_plan_results(plan, contract.digest(plan_path), home / "collection")
    atomic(validation_path, validation)
    print(json.dumps(validation["summary"]))


if __name__ == "__main__":
    main()
