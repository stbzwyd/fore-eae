#!/usr/bin/env python3
"""C1-C4 CfDemoDataset / MixtureDataset checks on real data (CPU).

C1 raw:        a CfDemoDataset item carries the segment's caption, state = qpos[t], action chunk = qpos[t+1..t+50]
               (held at the segment end), images = the cf_expert npz frames (CHW).
C2 mixture:    indices below len(base) return the base LeRobot items unchanged; the mixture length makes the extra
               share equal --cf-fraction; indices above wrap over the extra set.
C3 check path: through StepCheckDataset a cf sample's true chunk / prompt tokens / images equal the plain transform of
               the same raw item, labels = [1, progress, done, negative?, other?], the negative caption's tokens
               differ from the prompt's, and the other chunk equals the plain transform of the sibling's shifted chunk.
C4 layout:     cf and base samples have identical keys, shapes and dtypes (they are collated together).

  JAX python: python tests/t_cf_dataset.py <cf_demos dir>
"""
import json
import os
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "training"))
import eae_config  # noqa: E402

eae_config.prepare_imports()
os.environ.setdefault("EAE_STEPS_DIR", str(eae_config.STEPS))
os.environ.setdefault("EAE_LOWDIM", str(eae_config.FEATURES / "lowdim.npz"))
CF = Path(sys.argv[1]).resolve()
FRACTION = 0.25

import numpy as np  # noqa: E402

from openpi.training import data_loader  # noqa: E402

results = {}


def check(name, ok, **info):
    results[name] = dict(passed=bool(ok), **info)
    print(name, "PASS" if ok else "FAIL", info, flush=True)


_, cfg = eae_config.build_config(variant="check", exp_name="t")
data_config = cfg.data.create(cfg.assets_dirs, cfg.model)
os.environ.pop("EAE_CF_DEMOS", None)
base = data_loader.create_torch_dataset(data_config, cfg.model.action_horizon, cfg.model)
os.environ["EAE_CF_DEMOS"], os.environ["EAE_CF_FRACTION"] = str(CF), str(FRACTION)
mixed = data_loader.create_torch_dataset(data_config, cfg.model.action_horizon, cfg.model)
assert isinstance(mixed, data_loader.MixtureDataset), type(mixed)
extra = mixed._extra
segments = json.loads((CF / "segments.json").read_text())
rng = np.random.default_rng(0)
picks = rng.choice(len(extra), 16, replace=False).tolist() + [segments[0]["hi"] - 1, segments[1]["lo"]]

# C1
c1, H = [], cfg.model.action_horizon
for f in picks:
    item = extra[f]
    s = next(s for s in segments if s["lo"] <= f < s["hi"])
    state = np.load(CF / "state.npy")
    images = np.load(CF / "images.npy", mmap_mode="r")
    want = state[np.minimum(np.arange(f + 1, f + 1 + H), s["hi"] - 1)]
    ok = item["prompt"] == s["caption"] and np.array_equal(item["observation.state"], state[f])
    ok &= np.array_equal(item["action"], want) and item["action"].shape == (H, 14)
    ok &= all(np.array_equal(item[f"observation.images.{n}"], images[f, c].transpose(2, 0, 1))
              for c, n in enumerate(extra.CAMERAS))
    ok &= item["cf_check"]["negative"] in s["negatives"] if s["negatives"] else item["cf_check"]["negative"] is None
    c1.append(bool(ok))
check("C1_raw_items", all(c1), n_ok=int(sum(c1)), n=len(c1))

# C2
n = len(base)
same = all(np.array_equal(np.asarray(mixed[i]["action"]), np.asarray(base[i]["action"])) and mixed[i]["prompt"] == base[i]["prompt"]
           for i in rng.integers(0, n, 4).tolist())
share = (len(mixed) - n) / len(mixed)
wrap = mixed[n + len(extra) + 3]["prompt"] == extra[3]["prompt"]
check("C2_mixture", same and abs(share - FRACTION) < 1e-3 and wrap, base=n, extra=len(extra), mixed=len(mixed), share=share)

# C3
wrapped = data_loader.transform_dataset(mixed, data_config, model_config=cfg.model)
assert isinstance(wrapped, data_loader.StepCheckDataset), type(wrapped)
transform = wrapped._transform
c3, worst_other, n_other = [], 0.0, 0
for f in picks:
    raw = extra[f]
    seen = {}
    pick = extra._chunk

    def chunk(s, t, seen=seen):  # record the sibling chunk the wrapper draws
        out = pick(s, t)
        if s is not next(x for x in extra._segments if x["lo"] <= f < x["hi"]):
            seen["other"] = (s, t, out.copy())
        return out

    extra._chunk = chunk
    item = wrapped[n + f]
    extra._chunk = pick
    s = next(x for x in segments if x["lo"] <= f < x["hi"])
    plain = transform({k: v for k, v in raw.items() if k != "cf_check"})
    labels = item["ck_labels"]
    t = f - s["lo"]
    ok = np.allclose(item["actions"], plain["actions"], atol=1e-6) and np.array_equal(item["tokenized_prompt"], plain["tokenized_prompt"])
    ok &= all(np.array_equal(item["image"][k], plain["image"][k]) for k in plain["image"])
    ok &= labels[0] == 1 and abs(labels[1] - t / (s["hi"] - s["lo"])) < 1e-6 and labels[2] == float(s["hi"] - f <= cfg.model.ck_done_within)
    ok &= labels[3] == bool(s["negatives"]) and (labels[3] == 0 or not np.array_equal(item["ck_cf_tokenized_prompt"], item["tokenized_prompt"]))
    siblings = [x for x in segments if x["group"] == s["group"] and x is not s and x["lo"] != s["lo"]]
    ok &= labels[4] == bool(siblings)
    if labels[4] == 1:
        o, u, chunk_o = seen["other"]
        shifted = chunk_o.copy()
        joints = np.ones(14, dtype=bool)
        joints[list(cfg.model.fs_gripper_dims)] = False
        shifted[:, joints] += raw["observation.state"][joints] - np.load(CF / "state.npy")[o["lo"] + u, joints]
        ref = transform(dict({k: v for k, v in raw.items() if k != "cf_check"}, action=shifted))
        worst_other = max(worst_other, float(np.abs(ref["actions"] - item["ck_other_actions"]).max()))
        n_other += 1
    c3.append(bool(ok))
check("C3_check_path", all(c3) and worst_other < 1e-5, n_ok=int(sum(c3)), n=len(c3), other_checked=n_other, other_max_err=worst_other)

# C4
a, b = wrapped[n + picks[0]], wrapped[0]
layout = lambda x: {k: (np.shape(v), np.asarray(v).dtype.str) if not isinstance(v, dict) else layout(v) for k, v in x.items()}  # noqa: E731
check("C4_same_layout", layout(a) == layout(b), cf=str(layout(a)) if layout(a) != layout(b) else "", base=str(layout(b)) if layout(a) != layout(b) else "")

out = Path(__file__).resolve().parent / "t_cf_dataset_results.json"
out.write_text(json.dumps(results, indent=2))
print("ALL PASS" if all(r["passed"] for r in results.values()) else "SOME FAILED")
