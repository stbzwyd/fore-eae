"""CPU packer for the new fixed-scene arm/object and grasp-to-push collection.

Creates new datasets only. The final DATA_READY.json is written last. Duplicate
task/episode/step identities from independent panels receive separate namespaces.
"""
from __future__ import annotations

import argparse
import collections
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys

from collect_cf import ROOT, DEFAULT, atomic, read, terminal
from push_pairs import contract_module, paths


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=DEFAULT)
    parser.add_argument("--execute", action="store_true")
    args = parser.parse_args()
    manifest = read(args.manifest)
    destination = Path(manifest["combined_cf_path"])
    print(json.dumps(dict(output=str(destination), execute=args.execute,
                         motion_pair_sampling_fraction_target=8845/82800)))
    if not args.execute:
        return
    if (destination / "DATA_READY.json").exists():
        print((destination / "DATA_READY.json").read_text())
        return
    if destination.exists():
        raise RuntimeError("Incomplete final pack preserved at " + str(destination))
    result_root = Path(manifest["results_path"])
    if not all(terminal(result_root, s) for s in manifest["scene_attempts"]):
        raise RuntimeError("Some frozen CF scene attempts are still pending")
    contract = contract_module()
    home, plan_path, validation_path = paths(manifest)
    plan, validation = read(plan_path), read(validation_path)
    contract.verify_plan(plan)
    if any(r["status"] == "pending" for r in validation["results"]):
        raise RuntimeError("Some planned push attempts are still pending")
    if validation["plan_sha256"] != contract.digest(plan_path):
        raise ValueError("Push validation does not belong to the frozen plan")
    sys.path.insert(0, str(ROOT / "eval"))
    import eae_launch
    import numpy as np

    new_cf = Path(manifest["new_only_cf_path"])
    if not (new_cf / "summary.json").exists():
        subprocess.run([str(eae_launch.SIM), "-B", str(ROOT/"training/build_cf_demos.py"),
                        "--out", str(new_cf), str(result_root)], check=True)
    inputs = [Path(manifest["existing_cf_path"]), new_cf]
    new_motion = home / "packed_motion"
    if validation["summary"]["train_positive_count"]:
        import build_motion_demos
        if not (new_motion / "summary.json").exists():
            build_motion_demos.pack(plan_path, validation_path, new_motion)
        inputs.append(new_motion)
    segments, total, motion_frames = [], 0, 0
    for index, source in enumerate(inputs):
        for original in read(source / "segments.json"):
            s = dict(original)
            length = s["hi"] - s["lo"]
            motion = bool(s.get("pair_id")) or s["group"].startswith("motion/")
            s.update(lo=total, hi=total+length, source_pack=str(source),
                     source_group=original["group"], group=f"scale_source{index}/"+original["group"],
                     is_motion_pair=motion, scale_source="motion_pair" if motion else "arm_object")
            segments.append(s)
            total += length
            motion_frames += length if motion else 0
    required = total * (3*240*320*3 + 14*4)
    if shutil.disk_usage(destination.parent).free < required + 10*1024**3:
        raise RuntimeError("Insufficient space for new combined pack; old data preserved")
    destination.mkdir(parents=True)
    images = np.lib.format.open_memmap(destination/"images.npy", mode="w+", dtype=np.uint8,
                                      shape=(total,3,240,320,3))
    state = np.lib.format.open_memmap(destination/"state.npy", mode="w+", dtype=np.float32,
                                     shape=(total,14))
    offset = 0
    for source in inputs:
        src_images = np.load(source/"images.npy", mmap_mode="r", allow_pickle=False)
        src_state = np.load(source/"state.npy", mmap_mode="r", allow_pickle=False)
        assert len(src_images) == len(src_state)
        for start in range(0,len(src_state),64):
            stop = min(start+64,len(src_state))
            images[offset+start:offset+stop] = src_images[start:stop]
            state[offset+start:offset+stop] = src_state[start:stop]
        offset += len(src_state)
    assert offset == total
    images.flush(); state.flush()
    atomic(destination/"segments.json",segments)
    summary = dict(status="READY", protocol="scaleup_cf_pack_v1", cf_path=str(destination),
              frames=total,segments=len(segments),segments_sha256=sha(destination/"segments.json"),
              per_kind=dict(collections.Counter(s["kind"] for s in segments)),
              motion_pair_frames=motion_frames,motion_pair_frame_fraction_physical=motion_frames/total,
              motion_pair_sampling_fraction_target=8845/82800,
              motion_segment_indices=[i for i,s in enumerate(segments) if s["is_motion_pair"]],
              source_packs=[str(p) for p in inputs],scene_manifest_sha256=sha(args.manifest),
              new_push_positive_pairs=validation["summary"]["train_positive_count"],
              fixed_scene_attempts=800,raw_failures_preserved_at=str(result_root),
              excluded_new_motion_types=["press_to_raise","release_to_close"])
    atomic(destination/"summary.json",summary)
    atomic(destination/"DATA_READY.json",summary)
    print(json.dumps(summary,indent=2))


if __name__ == "__main__":
    main()
