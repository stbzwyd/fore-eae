"""Read-only E0 task-vs-step prompt gap; not CE training or E1 planner evaluation.

Reuses the frozen E0 v1.1 trivial-start predicate without modifying its source.
Outputs are NEW exclusive files. The old success criterion remains unchanged.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import datetime as dt
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "eval"))
from s3_motion_follow import trivial


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def exact_cluster_swap_p(differences):
    """Exact one-sided scene-block label-swap test under scene exchangeability.

    All step outcomes in a scene swap together. DP counts the full null support,
    not a Monte Carlo approximation. This is not a training-seed population test.
    """
    values = [int(d) for d in differences if d]
    observed = sum(values)
    counts = Counter({0: 1})
    for value in values:
        nxt = Counter()
        for total, count in counts.items():
            nxt[total + value] += count
            nxt[total - value] += count
        counts = nxt
    return sum(count for total, count in counts.items() if total >= observed) / (1 << len(values))


def statistics(rows):
    if not rows:
        raise ValueError("empty paired population")
    scenes = defaultdict(list)
    for row in rows:
        scenes[row["key"][:2]].append(row)
    by_task = defaultdict(list)
    for scene, group in sorted(scenes.items()):
        by_task[scene[0]].append((len(group), sum(r["step_success"] - r["task_success"] for r in group)))
    count = len(rows)
    task_success = sum(r["task_success"] for r in rows)
    step_success = sum(r["step_success"] for r in rows)
    differences = [sum(r["step_success"] - r["task_success"] for r in group) for group in scenes.values()]
    rng = np.random.default_rng(20261026)
    numerator = np.zeros(2000)
    denominator = np.zeros(2000)
    for groups in by_task.values():
        array = np.asarray(groups)
        sample = array[rng.integers(len(groups), size=(2000, len(groups)))]
        denominator += sample[:, :, 0].sum(axis=1)
        numerator += sample[:, :, 1].sum(axis=1)
    return dict(
        paired_steps=count, scenes=len(scenes), tasks=len(by_task),
        task_success=task_success, step_success=step_success,
        task_rate=task_success / count, step_rate=step_success / count,
        delta= (step_success - task_success) / count,
        wins=sum(r["step_success"] > r["task_success"] for r in rows),
        losses=sum(r["step_success"] < r["task_success"] for r in rows),
        delta_ci95_scene_bootstrap=np.percentile(numerator / denominator, [2.5, 97.5]).tolist(),
        p_one_sided_exact_scene_swap=exact_cluster_swap_p(differences),
        by_task={task: dict(paired_steps=sum(n for n, _ in groups), delta_sum=sum(d for _, d in groups))
                 for task, groups in sorted(by_task.items())},
    )


def load(name, files):
    base = ROOT / "eval/results" / name
    for p in (base / "spec.json", base / "summary.json"):
        if not p.is_file():
            raise ValueError(f"missing run metadata: {p}")
        files[str(p)] = sha(p)
    spec = json.loads((base / "spec.json").read_text())
    summary = json.loads((base / "summary.json").read_text())
    if summary.get("complete") is not True or spec.get("arm") != "step" or spec.get("candidates") is not None:
        raise ValueError("only complete ordinary E0 runs are accepted")
    output = {}
    for path in sorted(base.glob("*/episode*/result.json")):
        files[str(path)] = sha(path)
        result = json.loads(path.read_text())
        if result.get("skipped"):
            continue
        if result.get("complete") is not True:
            raise ValueError("incomplete scene")
        rows = {(r["step"], r["condition"]): r for r in result["rollouts"] if r["condition"] in {"task", "step"}}
        if len(rows) != 2 * len(result["steps"]):
            raise ValueError("task/step records are missing or duplicated")
        for k in range(len(result["steps"])):
            task, step = rows[k, "task"], rows[k, "step"]
            if task["instruction"] != result["language"] or step["instruction"] != result["steps"][k]["caption"]:
                raise ValueError("condition is not actual task language or expert step caption")
            if task["budget"] != step["budget"] or task["start"] != step["start"]:
                raise ValueError("paired saved robot start state or budget differs")
            flags = []
            for condition, row in [("task", task), ("step", step)]:
                trace = path.parent / f"step{k}_{condition}.npz"
                files[str(trace)] = sha(trace)
                with np.load(trace) as data:
                    if not len(data["objects"]):
                        raise ValueError("empty trace")
                    flags.append(trivial(result, k, row, data["objects"][0]))
            key = result["task"], result["episode"], k
            if key in output:
                raise ValueError("duplicate paired key")
            output[key] = dict(key=key, task_success=int(task["success"]), step_success=int(step["success"]),
                               trivial=any(flags))
    legacy = statistics(list(output.values()))
    for condition in ("task", "step"):
        cell = summary["conditions"][condition]
        if cell["rollouts"] != legacy["paired_steps"] or cell["successes"] != legacy[f"{condition}_success"]:
            raise ValueError("raw pairs do not exactly reproduce historical summary")
    return output, spec


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", nargs="+", default=["e0_b0_dev8", "e0_s3ctrl_dev8", "e0_s3v2_dev8"])
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError("refusing to replace an old audit")
    files = {}
    loaded = {name: load(name, files) for name in args.runs}
    populations = [set(rows) for rows, _ in loaded.values()]
    if any(keys != populations[0] for keys in populations[1:]):
        raise ValueError("runs have different scene/step populations; no silent intersection")
    excluded = {key for key in populations[0] if any(rows[key]["trivial"] for rows, _ in loaded.values())}
    out = dict(protocol="exploratory_existing_E0_task_step_oracle_prompt_gap_v1",
               created_utc=dt.datetime.now(dt.timezone.utc).isoformat(), runs={},
               excluded_trivial_union=len(excluded), common_scene_steps=len(populations[0]),
               scope="Expert-state prompt intervention only, not CE training benefit, planner quality or autonomous E1 upper bound. Historical data were already observed; no prospective claim.",
               inference="Exact scene-block label-swap p assumes independent scene-wise exchangeability; fixed tasks/checkpoints, not training-seed population inference. CI is fixed-task stratified scene bootstrap (2000 draws, seed20261026).")
    for name, (rows, spec) in loaded.items():
        out["runs"][name] = dict(checkpoint=spec["checkpoint"], legacy=statistics(list(rows.values())),
                                 filtered_common=statistics([row for key, row in rows.items() if key not in excluded]))
    paths = [Path(__file__), ROOT / "eval/step_eval.py", ROOT / "eval/eae_run.py", ROOT / "eval/s3_motion_follow.py"]
    out["current_source_sha256"] = {str(p): sha(p) for p in paths}
    if files != {p: sha(p) for p in files}:
        raise RuntimeError("historical input changed during analysis")
    out["input_sha256"] = files
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x") as stream:
        json.dump(out, stream, indent=2, allow_nan=False)
        stream.write("\n")
    for name, values in out["runs"].items():
        stats = values["filtered_common"]
        print(name, json.dumps({k: stats[k] for k in ("paired_steps", "task_success", "step_success", "delta", "wins", "losses", "delta_ci95_scene_bootstrap", "p_one_sided_exact_scene_swap")}))
    print("excluded_trivial_union", len(excluded), "output", args.output)


if __name__ == "__main__":
    main()
