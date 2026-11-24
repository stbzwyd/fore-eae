"""Collect fixed private stack-scene pairs, using the RoboTwin simulation interpreter."""

import argparse
import fcntl
import json
import os
from pathlib import Path
import sys
import time
import traceback
import zipfile

import numpy as np

HERE = Path(__file__).resolve().parent
E = HERE.parents[1]
sys.path.insert(0, str(E / "eval"))
import eae_run
import cf_expert
from expert import TASK, Infeasible, prefix_paths, record_branch

FIRST_SEED = 2400000


def save_npz(path, arrays):
    temporary = path.with_name(f".{path.name}.{os.getpid()}.partial")
    try:
        with zipfile.ZipFile(temporary, "w", zipfile.ZIP_DEFLATED, compresslevel=1) as archive:
            for name, value in arrays.items():
                with archive.open(name+".npy", "w", force_zip64=True) as member:
                    np.lib.format.write_array(member, np.asarray(value), allow_pickle=False)
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def collect(official, args, out, seed, episode):
    folder = out / f"seed{seed}"
    folder.mkdir(parents=True, exist_ok=True)
    with (folder / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        terminal = folder / "result.json"
        if terminal.is_file():
            old = json.loads(terminal.read_text())
            if (old.get("protocol") != "relation_cf_20261124" or old["seed"] != seed
                    or old["episode"] != episode or old["status"] not in ("success", "infeasible")):
                raise ValueError(f"unexpected existing result: {terminal}")
            return old
        row = dict(protocol="relation_cf_20261124", kind="relation", task=TASK, seed=seed,
                   episode=episode, pair_id=f"stack_blocks_three_relation_{seed}",
                   branches={}, started_unix=time.time())
        try:
            paths = prefix_paths(official, args, episode, seed)
            for branch, choices in (("true", (None,)), ("cf_relation", ("arm_side", "opposite_side"))):
                attempts = []
                for side in choices:
                    try:
                        meta, arrays = record_branch(official, args, episode, seed, paths, branch, side)
                    except Infeasible as exc:
                        attempts.append(dict(side=side, success=False, reason=str(exc)))
                        continue
                    attempts.append(dict(side=side, success=meta["success"], geometry=meta["geometry"]))
                    if not meta["success"]:
                        del arrays
                        continue
                    path = folder / (branch + ".npz")
                    save_npz(path, arrays)
                    del arrays
                    meta.update(artifact=path.name, attempts=attempts)
                    row["branches"][branch] = meta
                    break
                else:
                    row["branches"][branch] = dict(success=False, frames=0, attempts=attempts)
                    raise Infeasible(f"{branch} had no feasible placement after {len(attempts)} attempt(s)")
            row["status"] = "success"
        except Infeasible as exc:
            row.update(status="infeasible", reason=str(exc))
        except Exception:
            eae_run.atomic(folder / "error.json", dict(row, status="technical_error",
                           error=traceback.format_exc(), ended_unix=time.time()))
            raise
        row["ended_unix"] = time.time()
        eae_run.atomic(terminal, row)
        return row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    seeds_arg = parser.add_mutually_exclusive_group(required=True)
    seeds_arg.add_argument("--seed", type=int)
    seeds_arg.add_argument("--seeds", help="comma-separated frozen private seeds")
    parser.add_argument("--episode", type=int, help="single-seed mode; must match its frozen ordinal")
    opt = parser.parse_args()
    seeds = [opt.seed] if opt.seed is not None else list(map(int, opt.seeds.split(",")))
    if len(set(seeds)) != len(seeds) or not all(FIRST_SEED <= s < FIRST_SEED+150 for s in seeds):
        parser.error("use distinct frozen seeds 2400000 through 2400149")
    if opt.episode is not None and (len(seeds) != 1 or opt.episode != seeds[0]-FIRST_SEED):
        parser.error("episode must be the registered ordinal seed - 2400000")
    out = opt.out.resolve()
    sys.path.insert(0, str(eae_run.OFFICIAL))
    import run_native
    run_native.HERE = out.parent / "expert_runtime"
    (run_native.HERE / "logs").mkdir(parents=True, exist_ok=True)
    _, _, official = run_native.load_runtime(f"relationcf-{os.getpid()}")
    cf_expert.cache_planners()
    args, _ = official.load_task_args(dict(task_name=TASK, task_config="demo_clean",
                                          policy_name="relation-cf", ckpt_setting="expert"))
    args.update(render_freq=0, eval_mode=True, eval_video_log=False, save_data=False, need_plan=True)
    for seed in seeds:
        row = collect(official, args, out, seed, seed-FIRST_SEED)
        print(json.dumps(dict(seed=seed, episode=row["episode"], status=row["status"],
                              reason=row.get("reason"), frames={k: v["frames"] for k,v in row["branches"].items()})),
              flush=True)


if __name__ == "__main__":
    main()
