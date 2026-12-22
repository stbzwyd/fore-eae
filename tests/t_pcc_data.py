#!/usr/bin/env python3
"""D1-D7 PCC data checks on real LeRobot/CF data, CPU only."""
import argparse
from collections import Counter
import dataclasses
import json
import os
from pathlib import Path
import sys

os.environ.setdefault("JAX_PLATFORMS", "cpu")
os.environ.setdefault("OMP_NUM_THREADS", "8")
os.environ.setdefault("PYTHONDONTWRITEBYTECODE", "1")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "training"))
import eae_config

eae_config.prepare_imports()
os.environ.setdefault("EAE_STEPS_DIR", str(eae_config.STEPS))
os.environ.setdefault("EAE_LOWDIM", str(eae_config.FEATURES / "lowdim.npz"))

import numpy as np
from openpi.training import data_loader


def layout(value):
    if isinstance(value, dict):
        return {k: layout(v) for k, v in value.items()}
    return (np.shape(value), np.asarray(value).dtype.str)


def check_episode_subset(path, model_config):
    """D6: real frame mapping, complete sibling groups and unchanged default indexing."""
    previous = os.environ.pop("EAE_CF_EPISODES", None)
    try:
        args = (str(path.resolve()), model_config.action_horizon, model_config.ck_done_within,
                model_config.fs_gripper_dims)
        full = data_loader.CfDemoDataset(*args, sibling_negative=True)
        os.environ["EAE_CF_EPISODES"] = "0-2"
        subset = data_loader.CfDemoDataset(*args, sibling_negative=True)
        selected = [s for s in full._segments if 0 <= s["episode"] <= 2]
        expected_frames = np.concatenate([np.arange(s["lo"], s["hi"]) for s in selected])
        expected_members = {s["lo"] for s in selected}
        ok = np.array_equal(subset._frames, expected_frames) and len(subset) == len(expected_frames)
        ok &= {s["lo"] for s in subset._segments} == expected_members
        ok &= all(0 <= s["episode"] <= 2 for s in subset._segments)
        ok &= all(len({subset._segments[i]["episode"] for i in ids}) == 1 for ids in subset._groups.values())
        rng = np.random.default_rng(6)
        codes = Counter()
        joints = np.ones(full._state.shape[-1], bool)
        joints[list(model_config.fs_gripper_dims)] = False
        for index in rng.integers(0, len(subset), 128):
            frame = int(subset._frames[index])
            item = subset[int(index)]
            s = subset._segments[subset._seg_of[frame]]
            cf = item["cf_check"]
            codes[int(cf["kind"])] += 1
            ok &= np.array_equal(item["observation.state"], full._state[frame])
            ok &= np.array_equal(item["action"], full._chunk(s, frame-s["lo"]))
            ok &= item["prompt"] == s["caption"] and 0 <= s["episode"] <= 2
            if cf["kind"] == 5:
                matches = []
                for i in subset._groups[s["group"]]:
                    other = subset._segments[i]
                    if other is s or other["caption"] != cf["negative"]:
                        continue
                    ok &= other["lo"] in expected_members and 0 <= other["episode"] <= 2
                    t = min(frame-s["lo"], other["hi"]-other["lo"]-1)
                    chunk = subset._chunk(other, t).copy()
                    chunk[:, joints] += subset._state[frame,joints] - subset._state[other["lo"]+t,joints]
                    matches.append(np.array_equal(chunk, cf["other"]))
                ok &= any(matches)
        os.environ.pop("EAE_CF_EPISODES")
        restored = data_loader.CfDemoDataset(*args)
        default_ok = len(restored) == len(full) == len(full._state)
        default_ok &= np.array_equal(restored._frames, np.arange(len(full._state)))
        default_ok &= restored._segments == full._segments
        for frame in (0, 31, len(restored)-1):
            item = restored[frame]
            s = full._segments[full._seg_of[frame]]
            default_ok &= np.array_equal(item["action"], full._chunk(s, frame-s["lo"]))
            default_ok &= item["prompt"] == s["caption"]
        fraction = len(subset)/len(full)
        ok &= default_ok and 0.05 <= fraction <= 0.15
        return dict(passed=bool(ok), full_frames=len(full), selected_frames=len(subset), fraction=fraction,
                    full_segments=len(full._segments), selected_segments=len(subset._segments),
                    episodes=sorted({s["episode"] for s in subset._segments}), checked_samples=128,
                    kind_counts=dict(codes), default_identity=bool(default_ok))
    finally:
        if previous is None:
            os.environ.pop("EAE_CF_EPISODES", None)
        else:
            os.environ["EAE_CF_EPISODES"] = previous


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cf_demos", type=Path)
    parser.add_argument("--base-samples", type=int, default=3000)
    parser.add_argument("--cf-samples", type=int, default=2000)
    parser.add_argument("--only-d6", action="store_true", help="run the new subset regression without repeating D1–D5")
    args = parser.parse_args()
    if args.only_d6:
        _, cfg = eae_config.build_config(variant="check", exp_name="t_pcc_data_d6")
        result = check_episode_subset(args.cf_demos, cfg.model)
        out = Path(__file__).with_name("t_pcc_data_d6_results.json")
        out.write_text(json.dumps({"D6_episode_subset": result}, indent=2) + "\n")
        print("D6_episode_subset", "PASS" if result["passed"] else "FAIL", result, flush=True)
        return 0 if result["passed"] else 1
    results = {}

    def check(name, ok, **info):
        results[name] = dict(passed=bool(ok), **info)
        print(name, "PASS" if ok else "FAIL", info, flush=True)

    os.environ.pop("EAE_CF_DEMOS", None)
    _, cfg = eae_config.build_config(variant="check", exp_name="t_pcc_data")
    data_config = cfg.data.create(cfg.assets_dirs, cfg.model)
    base = data_loader.create_torch_dataset(data_config, cfg.model.action_horizon, cfg.model)
    restricted_config = dataclasses.replace(cfg.model, ck_cf_kinds=("arm", "object", "motion"))
    restricted = data_loader.transform_dataset(base, data_config, model_config=restricted_config)
    default = data_loader.transform_dataset(base, data_config, model_config=cfg.model)
    within_config = dataclasses.replace(restricted_config, ck_pc_min_remaining=50)
    within = data_loader.transform_dataset(base, data_config, model_config=within_config)
    rng = np.random.default_rng(0)
    picks = rng.integers(0, len(base), args.base_samples)
    counts, default_counts = Counter(), Counter()
    within_counts, within_remaining = Counter(), Counter()
    within_ok = True
    pool_ok, labels_ok = True, True
    reverse_codes = {v: k for k, v in data_loader._CF_KIND_CODES.items()}
    example_base = None

    # Capture the exact string fed to the counterfactual tokenizer. The main
    # transform uses its original tokenizer, so this records only the CF prompt.
    for name, wrapped in (("restricted", restricted), ("default", default), ("within_step", within)):
        capture = {}
        tokenize = wrapped._tokenize

        def capture_tokenize(item, tokenize=tokenize):
            capture["prompt"] = item["prompt"]
            return tokenize(item)

        wrapped._tokenize = capture_tokenize
        for n, index in enumerate(picks):
            capture.clear()
            item = wrapped[int(index)]
            labels = item["ck_labels"]
            code = int(labels[5])
            labels_ok &= labels.shape == (6,) and labels.dtype == np.float32
            {"restricted": counts, "default": default_counts, "within_step": within_counts}[name][code] += 1
            if name == "restricted":
                example_base = item
                pool_ok &= code in (0, 1, 2, 3)
                if code:
                    frame = int(base[int(index)]["index"])
                    step_id = int(wrapped._step_of[frame])
                    pool_ok &= step_id >= 0 and capture.get("prompt") in wrapped._steps[step_id]["pools"][reverse_codes[code]]
            elif name == "within_step":
                if labels[3] > 0:
                    frame = int(base[int(index)]["index"])
                    step_id = int(wrapped._step_of[frame])
                    remaining = wrapped._steps[step_id]["hi"] - frame
                    late = remaining < 50
                    within_remaining["lt50" if late else "ge50"] += 1
                    within_ok &= code == 9 if late else code in (1, 2, 3)
                    within_ok &= bool(item["ck_cf_tokenized_prompt_mask"].any())
                else:
                    within_ok &= code == 0
            if (n + 1) % 500 == 0:
                print(f"{name}: {n + 1}/{len(picks)}", flush=True)
        wrapped._tokenize = tokenize
    check("D1_restricted_pools", pool_ok, samples=len(picks), counts=dict(counts),
          proportions={str(k): v / len(picks) for k, v in counts.items()})
    valid_default = sum(v for k, v in default_counts.items() if k)
    check("D2_default_pools", default_counts[4] > 0, counts=dict(default_counts),
          other_step_fraction_of_valid=default_counts[4] / max(valid_default, 1),
          note="Default keeps original kind-uniform draw order; 1/4–1/3 is descriptive, not a hard distribution bound.")

    extra = data_loader.CfDemoDataset(str(args.cf_demos.resolve()), cfg.model.action_horizon,
                                     cfg.model.ck_done_within, cfg.model.fs_gripper_dims,
                                     sibling_negative=True, sibling_min_diff=0.01)
    cf_picks = rng.integers(0, len(extra), args.cf_samples)
    cf_counts, sibling_ok, worst = Counter(), True, 0.0
    cf_sample_items = []
    joints = np.ones(extra._state.shape[-1], dtype=bool)
    joints[list(cfg.model.fs_gripper_dims)] = False
    for n, frame_value in enumerate(cf_picks):
        frame = int(frame_value)
        item = extra[frame]
        if n < 128:
            cf_sample_items.append(item)
        s = extra._segments[extra._seg_of[frame]]
        cf = item["cf_check"]
        kind = int(cf["kind"])
        cf_counts[kind] += 1
        siblings = [extra._segments[i] for i in extra._groups[s["group"]] if extra._segments[i] is not s]
        sibling_ok &= kind in (0, 5, 6, 7) and (kind != 6 or not siblings)
        if siblings:
            matches = []
            for other_segment in siblings:
                t = min(frame - s["lo"], other_segment["hi"] - other_segment["lo"] - 1)
                shifted = extra._chunk(other_segment, t).copy()
                shifted[:, joints] += extra._state[frame, joints] - extra._state[other_segment["lo"] + t, joints]
                error = float(np.max(np.abs(shifted - cf["other"])))
                own = extra._chunk(s, frame - s["lo"])
                different = float(np.abs(shifted[:, joints] - own[:, joints]).mean()) > 0.01
                eligible = different and other_segment["caption"] != s["caption"]
                if (kind == 5 and eligible and other_segment["caption"] == cf["negative"]) or (kind == 7 and not eligible):
                    matches.append(error)
            best = min(matches, default=float("inf"))
            worst = max(worst, best)
            sibling_ok &= best < 1e-6
            sibling_ok &= (cf["negative"] is None) if kind == 7 else (cf["negative"] is not None)
        if (n + 1) % 500 == 0:
            print(f"cf: {n + 1}/{len(cf_picks)}", flush=True)
    close_fraction = cf_counts[7] / max(len(cf_picks), 1)
    check("D3_paired_sibling", sibling_ok, counts=dict(cf_counts), sibling_close_fraction=close_fraction,
          report_required=close_fraction > 0.30, max_other_error=worst)

    mixed = data_loader.MixtureDataset(base, extra, 0.25)
    wrapped_mixed = data_loader.transform_dataset(mixed, data_config, model_config=restricted_config)
    example_cf = wrapped_mixed[len(base) + int(cf_picks[0])]
    cf_labels = example_cf["ck_labels"]
    check("D4_layout", labels_ok and cf_labels.shape == (6,) and cf_labels.dtype == np.float32
          and layout(example_base) == layout(example_cf),
          base_labels_shape=list(example_base["ck_labels"].shape), cf_labels_shape=list(cf_labels.shape),
          same_layout=layout(example_base) == layout(example_cf))
    captions = json.loads((eae_config.STEPS / "captions.json").read_text())
    kinds = sorted({cf["kind"] for steps in captions.values() for step in steps for cf in step["counterfactuals"]})
    unexpected = sorted(set(kinds) - {"arm", "object", "motion", "other_step"})
    check("D5_caption_kinds", not unexpected, kinds=kinds, unexpected=unexpected)
    d6 = check_episode_subset(args.cf_demos, cfg.model)
    check("D6_episode_subset", d6.pop("passed"), **d6)
    cf_checked = data_loader.transform_dataset(cf_sample_items, data_config, model_config=within_config)
    cf_before = Counter(int(item["cf_check"]["kind"]) for item in cf_sample_items)
    cf_after = Counter()
    cf_unaffected, invalid_caption_masked = True, True
    for index, raw in enumerate(cf_sample_items):
        labels = cf_checked[index]["ck_labels"]
        kind = int(labels[5]);cf_after[kind] += 1
        cf_unaffected &= kind == int(raw["cf_check"]["kind"]) and kind != 9
        if kind == 7:
            invalid_caption_masked &= raw["cf_check"]["negative"] is None and labels[3] == 0 and labels[4] == 1
    effective = sum(within_counts[kind] for kind in (1, 2, 3)) / max(len(picks), 1)
    check("D7_step_boundary_and_cf_mask", within_ok and within_remaining["lt50"] > 0
          and within_remaining["ge50"] > 0 and cf_unaffected and invalid_caption_masked
          and cf_before == cf_after,
          samples=len(picks), min_remaining=50, counts=dict(within_counts),
          counterfactual_remaining_counts=dict(within_remaining), pcc_effective_fraction=effective,
          report_required=effective < 0.05, cf_samples=len(cf_sample_items),
          cf_before_counts=dict(cf_before), cf_after_counts=dict(cf_after),
          cf_unaffected=bool(cf_unaffected), kind7_caption_masked=bool(invalid_caption_masked))
    out = Path(__file__).with_name("t_pcc_data_results.json")
    out.write_text(json.dumps(results, indent=2) + "\n")
    passed = all(value["passed"] for value in results.values())
    print("ALL PASS" if passed else "SOME FAILED", flush=True)
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
