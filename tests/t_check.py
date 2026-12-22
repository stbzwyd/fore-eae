#!/usr/bin/env python3
"""C1-C3 step check token checks on one GPU with base pi05 weights and random inputs.

C1 equivalence: with check tokens enabled, the flow-matching loss and sampled actions equal the upstream model's.
C2 read-only:   changing the check queries changes neither FM loss nor sampled actions; the check outputs depend on
                the candidate chunk and on the prompt; batched candidates equal one-at-a-time scoring.
C3 gradients:   the check losses reach the queries/head, the action expert, the VLM backbone and SigLIP, and not
                action_out_proj.
"""
import dataclasses
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "training"))
import eae_config  # noqa: E402

eae_config.prepare_imports()

import flax.nnx as nnx  # noqa: E402
import flax.traverse_util  # noqa: E402
import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402
import numpy as np  # noqa: E402

from openpi.models import model as _model  # noqa: E402
import openpi.shared.nnx_utils as nnx_utils  # noqa: E402
from openpi.training import weight_loaders  # noqa: E402

B = 2
results = {}


def check(name, ok, **info):
    results[name] = dict(passed=bool(ok), **{k: float(v) if np.ndim(v) == 0 else v for k, v in info.items()})
    print(name, "PASS" if ok else "FAIL", info, flush=True)


def make_model(variant):
    _, cfg = eae_config.build_config(variant=variant, exp_name="t")
    model_cfg = cfg.model
    model = model_cfg.create(jax.random.key(1))
    state = nnx.state(model)
    params = weight_loaders._merge_params(BASE, state.to_pure_dict(), missing_regex=".*lora.*|fs_.*|ck_.*")
    state.replace_by_pure_dict(jax.tree.map(jnp.asarray, params))
    nnx.update(model, state)
    return model_cfg, model


def random_batch(model_cfg, rng):
    obs_spec, act_spec = model_cfg.inputs_spec(batch_size=B)
    keys = iter(jax.random.split(rng, 32))

    def make(spec):
        if spec.dtype == jnp.float32:
            return jax.random.uniform(next(keys), spec.shape, minval=-1.0, maxval=1.0)
        if spec.dtype == jnp.int32:
            return jax.random.randint(next(keys), spec.shape, 0, 2048)
        return jnp.ones(spec.shape, spec.dtype)

    obs = jax.tree.map(make, obs_spec)
    # sample 0: step prompt with every negative; sample 1: task prompt, no counterfactual instruction
    labels = jnp.array([[1.0, 0.3, 1.0, 1.0, 1.0, 0.0], [0.0, 0.0, 0.0, 0.0, 1.0, 0.0]])
    obs = dataclasses.replace(obs, ck_labels=labels)
    actions = jnp.cumsum(0.05 * jax.random.normal(next(keys), act_spec.shape), axis=1)
    return obs, actions


BASE = _model.restore_params(str(eae_config.CONTROL / "assets" / "pi05_base_official_jax" / "params"),
                             restore_type=np.ndarray)
base_cfg, base = make_model("base")
ck_cfg, ck = make_model("check")
obs, actions = random_batch(ck_cfg, jax.random.key(3))
obs_plain = dataclasses.replace(obs, ck_cf_tokenized_prompt=None, ck_cf_tokenized_prompt_mask=None,
                                ck_other_actions=None, ck_labels=None)
rng = jax.random.key(5)
noise = jax.random.normal(jax.random.key(9), actions.shape)

# C1
fm_base = base.compute_loss(rng, obs_plain, actions, train=False)
loss_ck, metrics = ck.compute_loss_and_metrics(rng, obs, actions, train=False)
check("C1_fm_loss_equal", jnp.array_equal(fm_base, metrics_fm := ck.compute_loss(rng, obs_plain, actions)),
      max_diff=jnp.max(jnp.abs(fm_base - metrics_fm)))
check("C1_metric_fm_equal", jnp.allclose(metrics["fm_loss"], jnp.mean(fm_base), rtol=1e-6),
      aux_total=jnp.mean(loss_ck) - jnp.mean(fm_base), **{k: v for k, v in metrics.items() if k != "fm_loss"})
act_base = base.sample_actions(rng, obs_plain, noise=noise)
act_ck = ck.sample_actions(rng, obs_plain, noise=noise)
check("C1_sample_equal", jnp.array_equal(act_base, act_ck), max_diff=jnp.max(jnp.abs(act_base - act_ck)))
del base

# C2
cands = jnp.stack([actions, actions[:, ::-1], jnp.zeros_like(actions)], axis=1)  # (b, 3, ah, ad)
out = ck.check_chunks(obs_plain, cands)
single = jnp.stack([ck.check_chunks(obs_plain, cands[:, i : i + 1])[:, 0] for i in range(3)], axis=1)
check("C2_batched_equals_single", jnp.allclose(out, single, atol=5e-2), max_diff=jnp.max(jnp.abs(out - single)))
check("C2_depends_on_chunk", jnp.mean(jnp.abs(out[:, 1] - out[:, 0])) > 1e-4,
      change=jnp.mean(jnp.abs(out[:, 1] - out[:, 0])))
obs_cf = dataclasses.replace(obs_plain, tokenized_prompt=obs.ck_cf_tokenized_prompt)
out_cf = ck.check_chunks(obs_cf, cands)
check("C2_depends_on_prompt", jnp.mean(jnp.abs(out_cf - out)) > 1e-4, change=jnp.mean(jnp.abs(out_cf - out)))
# shared-prefix best-of-n: same chunks as separate sampling, same check outputs as check_chunks
noise_n = jnp.stack([noise, jax.random.normal(jax.random.key(10), noise.shape)], axis=1)  # (b, 2, ah, ad)
acts_n, out_n = ck.sample_and_check(obs_plain, noise_n)
sep = jnp.stack([ck.sample_actions(rng, obs_plain, noise=noise_n[:, i]) for i in range(2)], axis=1)
check("C2_shared_prefix_sampling_matches", jnp.allclose(acts_n, sep, atol=2e-2), max_diff=jnp.max(jnp.abs(acts_n - sep)))
out_sep = ck.check_chunks(obs_plain, acts_n)
check("C2_shared_prefix_check_matches", jnp.allclose(out_n, out_sep, atol=2e-2), max_diff=jnp.max(jnp.abs(out_n - out_sep)))
original = ck.ck_query.value
ck.ck_query.value = original + 1.0
metrics_q = ck.compute_loss_and_metrics(rng, obs, actions, train=False)[1]
act_q = ck.sample_actions(rng, obs_plain, noise=noise)
ck.ck_query.value = original
check("C2_queries_do_not_touch_actions",
      jnp.array_equal(metrics_q["fm_loss"], metrics["fm_loss"]) and jnp.array_equal(act_q, act_ck),
      act_diff=jnp.max(jnp.abs(act_q - act_ck)), nce_change=metrics_q["ck_nce"] - metrics["ck_nce"])


# C3
def aux_only(model):
    loss, m = model.compute_loss_and_metrics(rng, obs, actions, train=True)
    return jnp.mean(loss) - m["fm_loss"]


# gradients only for a representative subset (the GPU is shared with running evaluations)
subset = nnx_utils.PathRegex(".*(ck_|q_einsum|img/embedding|embedder|action_out_proj).*")
grads = nnx.grad(aux_only, argnums=nnx.DiffState(0, subset))(ck)
flat = {"/".join(map(str, k)): v for k, v in flax.traverse_util.flatten_dict(grads.to_pure_dict()).items()}
groups = {
    "ck_query": [k for k in flat if k.startswith("ck_query")],
    "ck_out": [k for k in flat if k.startswith("ck_out")],
    "action_expert": [k for k in flat if "llm" in k and "_1" in k],
    "vlm_backbone": [k for k in flat if "llm" in k and "_1" not in k and "embedder" not in k],
    "embedder": [k for k in flat if "embedder" in k],
    "siglip": [k for k in flat if "/img/" in k or k.startswith("PaliGemma/img")],
}
norms = {g: float(jnp.sqrt(sum(jnp.sum(jnp.square(flat[k].astype(jnp.float32))) for k in ks)))
         for g, ks in groups.items() if ks}
check("C3_aux_gradients_reach_all", all(v > 0 for v in norms.values()) and len(norms) == len(groups), **norms)
out_norm = float(jnp.sqrt(sum(jnp.sum(jnp.square(flat[k].astype(jnp.float32))) for k in flat
                              if k.startswith("action_out_proj"))))
check("C3_aux_no_grad_to_action_out_proj", out_norm == 0.0, norm=out_norm)

out = Path(__file__).resolve().parent / "t_check_results.json"
out.write_text(json.dumps(results, indent=2))
print("ALL PASS" if all(r["passed"] for r in results.values()) else "SOME FAILED")
