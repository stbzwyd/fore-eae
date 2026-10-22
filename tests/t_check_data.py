#!/usr/bin/env python3
"""D1-D4 StepCheckDataset checks on real data (CPU).

D1 identity:   with ck_step_prompt_prob=0 the wrapped sample equals the plain transformed sample (true actions,
               prompt tokens, state, images), i.e. stacking the other chunk does not change the true chunk.
D2 tokens:     re-tokenizing the sample's own prompt the way counterfactuals are tokenized reproduces its tokens.
D3 step prompt: with ck_step_prompt_prob=1 annotated frames carry the step caption (tokens differ from the task
               prompt), labels in range, a counterfactual whose tokens differ from the step prompt's.
D4 other chunk: the other chunk (model space) equals the source frame's own transformed chunk (arm joint deltas
               w.r.t. its own state, absolute grippers); the source frame lies in another step of the episode; it
               is valid on every annotated sample of an episode with more than one step.
"""
import dataclasses
import json
import os
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "training"))
import eae_config  # noqa: E402

eae_config.prepare_imports()
os.environ.setdefault("EAE_STEPS_DIR", str(eae_config.STEPS))
os.environ.setdefault("EAE_LOWDIM", str(eae_config.FEATURES / "lowdim.npz"))

import numpy as np  # noqa: E402

from openpi.training import data_loader  # noqa: E402

results = {}


def check(name, ok, **info):
    results[name] = dict(passed=bool(ok), **info)
    print(name, "PASS" if ok else "FAIL", info, flush=True)


def build(prob):
    _, cfg = eae_config.build_config(variant="check", exp_name="t", overrides=dict(ck_step_prompt_prob=prob))
    data_config = cfg.data.create(cfg.assets_dirs, cfg.model)
    raw = data_loader.create_torch_dataset(data_config, cfg.model.action_horizon, cfg.model)
    wrapped = data_loader.transform_dataset(raw, data_config, model_config=cfg.model)
    assert isinstance(wrapped, data_loader.StepCheckDataset), type(wrapped)
    plain = data_loader.TransformedDataset(raw, [])
    plain._transform = wrapped._transform  # the same composed transforms, without the wrapper
    return raw, wrapped, plain


raw, wrapped0, plain = build(0.0)
wrapped0._load()
captions = json.loads((Path(os.environ["EAE_STEPS_DIR"]) / "captions.json").read_text())
annotated = np.flatnonzero(wrapped0._step_of >= 0)
rng = np.random.default_rng(0)
frames = rng.choice(annotated, 24, replace=False).tolist() + rng.integers(0, len(raw), 8).tolist()

# D1 + D2
worst, tokens_ok, d2_ok = 0.0, True, True
for f in frames:
    a, b = wrapped0[f], plain[f]
    worst = max(worst, float(np.abs(np.asarray(a["actions"]) - np.asarray(b["actions"])).max()))
    tokens_ok &= np.array_equal(a["tokenized_prompt"], b["tokenized_prompt"]) and np.array_equal(a["state"], b["state"])
    tokens_ok &= all(np.array_equal(a["image"][k], b["image"][k]) for k in b["image"])
    prompt = raw[f]["prompt"]
    again = wrapped0._tokenize({"prompt": prompt, "state": a["state"][:14]})
    d2_ok &= np.array_equal(again["tokenized_prompt"], a["tokenized_prompt"])
    assert a["ck_labels"][0] == 0 and a["ck_labels"][3] == 0
check("D1_true_chunk_unchanged", worst == 0.0 and tokens_ok, max_diff=worst)
check("D2_retokenize_matches", d2_ok)

# D3 + D4
_, wrapped1, _ = build(1.0)
picked = {}
pick = wrapped1._other_frame


def record(rng, frame, step):
    picked[frame] = pick(rng, frame, step)
    return picked[frame]


wrapped1._other_frame = record
d3, d4_err, other_missing, wrong_step = [], 0.0, 0, 0
for f in frames[:24]:
    item = wrapped1[f]
    labels = item["ck_labels"]
    task_tokens = plain[f]["tokenized_prompt"]
    d3.append(bool(labels[0] == 1 and 0 <= labels[1] < 1 and labels[2] in (0, 1)
                   and not np.array_equal(item["tokenized_prompt"], task_tokens)
                   and (labels[3] == 0 or not np.array_equal(item["ck_cf_tokenized_prompt"], item["tokenized_prompt"]))))
    s = wrapped1._step_of[f]
    if len(wrapped1._siblings[s]) > 1:
        other_missing += labels[4] != 1
    if labels[4] == 1:
        j = picked[f]
        wrong_step += wrapped1._step_of[j] == s or wrapped1._step_of[j] not in wrapped1._siblings[s]
        d4_err = max(d4_err, float(np.abs(np.asarray(plain[j]["actions"]) - np.asarray(item["ck_other_actions"])).max()))
check("D3_step_prompt_samples", all(d3), n_ok=int(sum(d3)), n=len(d3))
check("D4_other_chunk_is_a_sibling_step_chunk", d4_err < 1e-4 and other_missing == 0 and wrong_step == 0,
      max_err=d4_err, missing=int(other_missing), wrong_step=int(wrong_step))
example = wrapped1[frames[0]]
print("example labels", example["ck_labels"].tolist())

out = Path(__file__).resolve().parent / "t_check_data_results.json"
out.write_text(json.dumps(results, indent=2))
print("ALL PASS" if all(r["passed"] for r in results.values()) else "SOME FAILED")
