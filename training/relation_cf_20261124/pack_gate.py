"""Pack the two certified expert rollouts per scene for the native CfDemoDataset."""

import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import random
import shutil
import tempfile

import numpy as np


HERE = Path(__file__).resolve().parent
DATA_ID = "stack_relation_cf_20261124"
TASK = "stack_blocks_three"
BRANCHES = ("true", "cf_relation")
CAMERAS = ("head", "left", "right")
SEEDS = tuple(range(2400000, 2400150))
RELATION_STEP = 6


class PairAuditMismatch(ValueError):
    """Readable, complete trajectories fail the paired-prefix requirement."""


def require(ok, message):
    if not ok:
        raise ValueError(message)


def load(path):
    return json.loads(path.read_text())


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile("w", dir=path.parent, delete=False) as handle:
        json.dump(value, handle, ensure_ascii=False, indent=2, allow_nan=False)
        handle.write("\n")
        temp = Path(handle.name)
    os.replace(temp, path)


def sha(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest() if hasattr(hashlib, "file_digest") else stream_sha(handle)


def stream_sha(handle):
    digest = hashlib.sha256()
    for chunk in iter(lambda: handle.read(1024 * 1024), b""):
        digest.update(chunk)
    return digest.hexdigest()


def artifact_path(folder, info, name):
    path = (folder / info["artifact"]).resolve()
    require(path.parent == folder.resolve() and path.name == f"{name}.npz",
            f"{folder.name}/{name}: unexpected raw artifact path")
    return path


def inspect_pair(folder, record):
    pair = record["pair_id"]
    info = record["branches"]
    require(set(info) == set(BRANCHES), f"{pair}: missing or unexpected branch")
    starts = {}
    for name in BRANCHES:
        branch = info[name]
        require(branch["success"] is True and branch["geometry"]["success"] is True,
                f"{pair}/{name}: terminal success disagrees with expert geometry")
        require(branch["arm"] in ("left", "right") and branch["relation_step"] == RELATION_STEP,
                f"{pair}/{name}: invalid arm/placement step")
        steps = branch["steps"]
        require(len(steps) > RELATION_STEP and len(steps) == len(info["true"]["steps"]),
                f"{pair}/{name}: incomplete expert step list")
        end = 0
        for number, step in enumerate(steps):
            require(step["step"] == number and step["lo"] == end and step["hi"] > end
                    and isinstance(step["caption"], str) and step["caption"].strip(),
                    f"{pair}/{name}: invalid step {number}")
            if number != RELATION_STEP:
                require(step["caption"] == info["true"]["steps"][number]["caption"],
                        f"{pair}/{name}: changed non-placement caption {number}")
            if number < RELATION_STEP:
                base = info["true"]["steps"][number]
                require((step["lo"], step["hi"]) == (base["lo"], base["hi"]),
                        f"{pair}/{name}: prefix step ranges differ at {number}")
            end = step["hi"]
        require(end == branch["frames"] and artifact_path(folder, branch, name).is_file(),
                f"{pair}/{name}: missing artifact or incomplete coverage")
        rel = steps[RELATION_STEP]
        prep = "on" if name == "true" else "beside"
        expected = f"place the green block {prep} the blue block with the {branch['arm']} arm"
        require(rel["caption"] == expected, f"{pair}/{name}: wrong relation caption: {rel['caption']!r}")
        starts[name] = rel["lo"]
    require(info["true"]["arm"] == info["cf_relation"]["arm"] and len(set(starts.values())) == 1,
            f"{pair}: arm or fork frame differs")


def verify_prefix(folder, record):
    """Compare decoded pixels, object identities/poses and native action targets through the fork observation."""
    info = record["branches"]
    fork = info["true"]["steps"][RELATION_STEP]["lo"]
    with np.load(artifact_path(folder, info["true"], "true"), allow_pickle=False) as a, \
         np.load(artifact_path(folder, info["cf_relation"], "cf_relation"), allow_pickle=False) as b:
        for key in ("qpos", "object_poses", *CAMERAS):
            aa, bb = a[key][:fork+1], b[key][:fork+1]
            if not np.array_equal(aa, bb):
                equal_rows = (aa == bb).reshape(len(aa), -1).all(axis=1) if aa.shape == bb.shape else []
                bad = np.flatnonzero(np.logical_not(equal_rows))
                first = str(bad[0]) if len(bad) else "shape"
                raise PairAuditMismatch(f"{record['pair_id']}: prefix/anchor differs for {key} at {first}")
        for name, data in zip(BRANCHES, (a, b)):
            poses = data["object_poses"]
            require(poses.shape == (info[name]["frames"], 3, 7) and np.isfinite(poses).all(),
                    f"{record['pair_id']}/{name}: invalid red/green/blue pose sequence")
        q1, q2 = a["qpos"], b["qpos"]
        shared = min(len(q1), len(q2))
        diff = np.flatnonzero(np.any(q1[fork+1:shared] != q2[fork+1:shared], axis=1))
        if len(diff) == 0:
            raise PairAuditMismatch(f"{record['pair_id']}: no divergent expert control targets")
        first_diff = int(fork+1+diff[0])
        if first_diff >= min(info[k]["steps"][RELATION_STEP]["hi"] for k in BRANCHES):
            raise PairAuditMismatch(f"{record['pair_id']}: first divergent target outside placement step")
    return dict(pair_id=record["pair_id"], seed=record["seed"], placement_first_frame=fork,
                identical_observations_including_anchor=fork+1, identical_prefix_actions=fork,
                first_divergent_qpos_frame=first_diff)


def scan(raw):
    pairs, absent, infeasible, receipts = [], [], [], {}
    for episode, seed in enumerate(SEEDS):
        folder = raw / f"seed{seed}"
        path = folder / "result.json"
        if not path.is_file():
            absent.append(seed)
            continue
        r = load(path)
        require(r["task"] == TASK and r["seed"] == seed and r["episode"] == episode
                and r["kind"] == "relation", f"{folder.name}: raw identity mismatch")
        receipts[str(seed)] = sha(path)
        if r["status"] == "infeasible":
            infeasible.append(seed)
            continue
        require(r["status"] == "success", f"{folder.name}: unknown terminal status {r['status']}")
        inspect_pair(folder, r)
        pairs.append((folder, r))
    require(len({r["pair_id"] for _, r in pairs}) == len(pairs), "Duplicate positive pair_id")
    return pairs, absent, infeasible, receipts


def training_segments(pairs):
    segs, sources = [], []
    offset = 0
    prefix_frames = 0
    relation_frames = 0
    for folder, rec in pairs:
        info = rec["branches"]
        prefix_frames += info["true"]["steps"][RELATION_STEP]["lo"]
        for name in BRANCHES:
            branch = info[name]
            start = offset
            other = "cf_relation" if name == "true" else "true"
            for step in branch["steps"]:
                number = step["step"]
                length = step["hi"]-step["lo"]
                active_relation = number == RELATION_STEP
                relation_frames += length if active_relation else 0
                # Siblings only for the actual intervention. At later steps the starting states differ.
                group = f"{rec['pair_id']}/step{number}"
                if not active_relation:
                    group += "/" + name
                segs.append(dict(lo=offset, hi=offset+length, caption=step["caption"], task=TASK,
                                 negatives=[info[other]["steps"][number]["caption"]] if active_relation else [],
                                 kind="relation", variant=name, group=group, pair_id=rec["pair_id"],
                                 seed=rec["seed"], episode=rec["episode"], step=number,
                                 is_relation_step=active_relation, is_motion_pair=False, split="train",
                                 source=str(folder / "result.json")))
                offset += length
            sources.append((artifact_path(folder, branch, name), start, offset))
    return segs, sources, offset, prefix_frames, relation_frames


def copy_arrays(dest, sources, total):
    required = total * (3*240*320*3+14*4)
    if shutil.disk_usage(dest).free < required:
        raise OSError(f"Insufficient space to write {required} bytes at {dest}")
    images = np.lib.format.open_memmap(dest/"images.npy", mode="w+", dtype=np.uint8,
                                       shape=(total, 3, 240, 320, 3))
    state = np.lib.format.open_memmap(dest/"state.npy", mode="w+", dtype=np.float32, shape=(total, 14))
    for path, lo, hi in sources:
        n = hi - lo
        with np.load(path, allow_pickle=False) as z:
            q = z["qpos"]
            require(q.shape == (n,14) and q.dtype == np.float32 and np.isfinite(q).all(),
                    f"Invalid qpos: {path}")
            state[lo:hi] = q
            for c, camera in enumerate(CAMERAS):
                data = z[camera]
                require(data.dtype == np.uint8 and data.shape == (n,240,320,3),
                        f"Invalid camera {camera} at {path}")
                images[lo:hi,c] = data
    images.flush()
    state.flush()


def run(raw, dest, gate, execute):
    reg = load(HERE / "REGISTRATION.json")
    require(tuple(reg["seeds"]) == SEEDS, "Frozen scene manifest differs from the registered 150 seeds")
    pairs, absent, rejected, receipts = scan(raw)
    summary = dict(data_id=DATA_ID, train_only=True, verified=False, attempted_scenes=150-len(absent),
                   positive_pairs=len(pairs), pending_seeds=absent, infeasible_seeds=rejected)
    if absent:
        summary["status"] = "PENDING"
        return summary
    segs, sources, total, repeated, relation = training_segments(pairs)
    summary.update(frames=total, relation_step_frames=relation, shared_prefix_frames_per_pair_summed=repeated,
                   frames_after_counting_common_prefix_once=total-repeated, segments=len(segs),
                   source_receipts_sha256=hashlib.sha256(json.dumps(receipts, sort_keys=True).encode()).hexdigest(),
                   registration_sha256=sha(HERE / "REGISTRATION.json"))
    if len(pairs) < 120 or total < 20000:
        summary["status"] = "FAIL"
    else:
        selected = random.Random(42).sample(pairs, 10)
        checks, failed = [], []
        for folder, rec in selected:
            try:
                checks.append(verify_prefix(folder, rec))
            except PairAuditMismatch as error:
                failed.append(dict(pair_id=rec["pair_id"], seed=rec["seed"], reason=str(error)))
        summary.update(status="FAIL" if failed else "CHECKED", verified_prefix_pairs=len(checks),
                       prefix_audit=checks, failed_prefix_audits=failed)
    if not execute:
        return summary
    if summary["status"] == "FAIL":
        write_json(gate, summary)
        return summary
    if dest.exists():
        existing = load(dest / "DATA_READY.json")
        for key in ("data_id", "frames", "positive_pairs", "registration_sha256", "source_receipts_sha256"):
            require(existing[key] == summary[key], f"Published {key} differs; refusing to overwrite {dest}")
        require(existing["status"] == "PASS" and existing["verified"] is True and
                sha(dest/"segments.json") == existing["segments_sha256"], "Published receipt mismatch")
        write_json(gate, existing)
        return existing
    dest.parent.mkdir(parents=True, exist_ok=True)
    # Use a sibling directory so readers can only see the pack after the final atomic rename.
    stage = Path(tempfile.mkdtemp(prefix=".relation_pack_", dir=dest.parent))
    try:
        copy_arrays(stage, sources, total)
        write_json(stage/"segments.json", segs)
        summary.update(status="PASS", verified=True, segments_sha256=sha(stage/"segments.json"),
                       dataset_root=str(dest), action_convention="qpos[t+1] with native step-end holding")
        write_json(stage/"summary.json", summary)
        write_json(stage/"DATA_READY.json", summary)
        stage.rename(dest)
    finally:
        if stage.exists():
            shutil.rmtree(stage)
    write_json(gate, summary)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", type=Path, default=HERE/"runtime/raw")
    parser.add_argument("--out", type=Path, default=HERE/"pack")
    action = parser.add_mutually_exclusive_group()
    action.add_argument("--execute", action="store_true", help="Publish only if all three data gates pass")
    action.add_argument("--audit-seed", type=int, help="Check a completed pair before the full batch finishes")
    args = parser.parse_args()
    if args.audit_seed is not None:
        if args.audit_seed not in SEEDS:
            parser.error("The seed must belong to the registered 150-scene panel")
        folder = args.raw / f"seed{args.audit_seed}"
        rec = load(folder / "result.json")
        require(rec["status"] == "success" and rec["seed"] == args.audit_seed and rec["task"] == TASK,
                f"{folder.name}: no successful pair")
        inspect_pair(folder, rec)
        print(json.dumps(verify_prefix(folder, rec)))
        return 0
    gate = HERE / "runtime/DATA_GATE.json"
    if args.execute:
        gate.parent.mkdir(parents=True, exist_ok=True)
        with (gate.parent/"pack.lock").open("a+b") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            try:
                result = run(args.raw, args.out, gate, True)
            except Exception as error:
                write_json(gate, dict(status="ERROR", verified=False, error=f"{type(error).__name__}: {error}"))
                raise
            if result["status"] == "PENDING":
                write_json(gate, result)
    else:
        result = run(args.raw, args.out, gate, False)
    print(json.dumps({k:v for k,v in result.items() if k not in ("prefix_audit", "pending_seeds", "infeasible_seeds")}))
    return {"PASS":0, "CHECKED":0, "PENDING":2, "FAIL":3}[result["status"]]


if __name__ == "__main__":
    raise SystemExit(main())
