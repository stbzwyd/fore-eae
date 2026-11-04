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
import subprocess
import sys
import time

from collect_cf import ROOT, DEFAULT, atomic, read

PUSH_TASKS = ("blocks_ranking_size", "handover_block", "move_can_pot")


def contract_module():
    sys.path.insert(0, str(ROOT / "training"))
    import prepare_motion_pairs as contract
    # Process-local campaign configuration, never edits old source or records.
    contract.SPLITS = {"train": [0, 49], "validation": [50, 59],
                       "test": [60, 69], "reserve": [70, 79]}
    return contract


def paths(manifest):
    home = ROOT / "training/scaleup_20261104/push_data"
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
    selected = motion.load_plan(plan_path, None, "grasp_to_push", {args.worker_task}, [], None)
    collection = home / "collection" / args.worker_task
    collection.mkdir(parents=True, exist_ok=True)
    backend = motion.RobotwinBackend(collection / "logs")
    completed = 0
    for item in selected:
        destination = collection / item["candidate"]["pair_id"]
        if (destination / "pair_result.json").exists():
            completed += 1
            continue
        if destination.exists():
            raise RuntimeError("Partial pair requires explicit review, preserved at " + str(destination))
        receipt = motion.collect_pair(item, backend, destination)
        completed += 1
        atomic(collection / "progress.json", dict(task=args.worker_task, completed=completed,
               expected=len(selected), last_pair_id=receipt["pair_id"], updated_unix=time.time()))
    print(json.dumps(dict(task=args.worker_task, complete=True, pairs=completed)))


def collect(args, manifest):
    home, plan_path, _ = paths(manifest)
    if not plan_path.exists():
        raise RuntimeError("Run prepare after source CF collection first")
    gpus = [int(x) for x in args.gpus.split(",")]
    assert gpus and len(gpus) == len(set(gpus))
    print(json.dumps(dict(tasks=PUSH_TASKS, gpus=gpus, execute=args.execute,
                         candidates=len(read(plan_path)["candidates"]))))
    if not args.execute:
        return
    sys.path.insert(0, str(ROOT / "eval"))
    import eae_launch
    def lane(index, gpu):
        rows = []
        for task in PUSH_TASKS[index::len(gpus)]:
            log = home / "logs" / f"{task}.log"
            log.parent.mkdir(parents=True, exist_ok=True)
            command = [str(eae_launch.SIM), "-B", "-u", str(Path(__file__).resolve()), "collect",
                       "--manifest", str(args.manifest.resolve()), "--worker-task", task]
            env = eae_launch.sim_environment(eae_launch.clean_environment(), gpu)
            with log.open("a") as stream:
                child = subprocess.Popen(command, cwd=ROOT / "eval", env=env,
                                         stdout=stream, stderr=subprocess.STDOUT)
                atomic(home/"runtime"/f"{task}.json", dict(pid=child.pid, gpu=gpu, started_unix=time.time()))
                rows.append(dict(task=task, exit_code=child.wait(), log=str(log)))
        return rows
    rows = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=len(gpus)) as pool:
        for group in pool.map(lambda item: lane(*item), enumerate(gpus)):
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
