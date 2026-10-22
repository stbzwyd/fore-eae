#!/usr/bin/env python3
"""T1-T3 model checks on one GPU with base pi05 weights and random inputs.

T1 equivalence: with EAE enabled, the flow-matching loss and sampled actions equal the upstream model's exactly.
T2 read-only:   changing the foresight queries changes neither FM loss nor sampled actions; changing the
                action chunk does change the foresight prediction (and not when action-agnostic).
T3 gradients:   the foresight loss reaches the queries/head, the action expert, the VLM backbone and SigLIP.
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
from openpi.training import weight_loaders  # noqa: E402

B = 2
results = {}


def check(name, ok, **info):
    results[name] = dict(passed=bool(ok), **{k: float(v) if np.ndim(v) == 0 else v for k, v in info.items()})
    print(name, "PASS" if ok else "FAIL", info, flush=True)


def make_model(variant):
    _, cfg = eae_config.build_config(variant=variant, exp_name="t")
    model_cfg = cfg.model
    # Random init, then every non-foresight parameter replaced by the base checkpoint (as the weight loader does).
    model = model_cfg.create(jax.random.key(1))
    state = nnx.state(model)
    params = weight_loaders._merge_params(BASE, state.to_pure_dict(), missing_regex=".*lora.*|fs_.*")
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
    if obs.fs_valid is not None:
        obs = dataclasses.replace(obs, fs_valid=jnp.ones_like(obs.fs_valid).at[0, -1].set(0.0))
    actions = jnp.cumsum(0.05 * jax.random.normal(next(keys), act_spec.shape), axis=1)
    return obs, actions


BASE = _model.restore_params(str(eae_config.CONTROL / "assets" / "pi05_base_official_jax" / "params"),
                             restore_type=np.ndarray)
base_cfg, base = make_model("base")
eae_cfg, eae = make_model("eae")
obs, actions = random_batch(eae_cfg, jax.random.key(3))
obs_plain = dataclasses.replace(obs, fs_target=None, fs_valid=None)
rng = jax.random.key(5)
noise = jax.random.normal(jax.random.key(9), actions.shape)

# T1
fm_base = base.compute_loss(rng, obs_plain, actions, train=False)
loss_eae, metrics = eae.compute_loss_and_metrics(rng, obs, actions, train=False)
fm_eae = eae.compute_loss_and_metrics(rng, obs_plain, actions, train=False)[0]
check("T1_fm_loss_equal", jnp.array_equal(fm_base, fm_eae), max_diff=jnp.max(jnp.abs(fm_base - fm_eae)))
check("T1_metric_fm_equal", jnp.allclose(metrics["fm_loss"], jnp.mean(fm_base), rtol=1e-6),
      fm=metrics["fm_loss"], aux_total=jnp.mean(loss_eae) - jnp.mean(fm_base),
      **{k: v for k, v in metrics.items() if k != "fm_loss"})
act_base = base.sample_actions(rng, obs_plain, noise=noise)
act_eae = eae.sample_actions(rng, obs_plain, noise=noise)
check("T1_sample_equal", jnp.array_equal(act_base, act_eae), max_diff=jnp.max(jnp.abs(act_base - act_eae)))
del base

# T2
pred = eae.predict_effects(obs_plain, actions)
# training path (prefix slice of the joint-pass cache) must match a prefix-only pass
err = jnp.mean(jnp.square(pred - obs.fs_target), axis=(-1, -2))
manual = jnp.mean(jnp.sum(err * obs.fs_valid, -1) / jnp.sum(obs.fs_valid, -1))
check("T2_joint_cache_matches_prefix_pass", jnp.allclose(manual, metrics["fs_reg"], rtol=2e-2),
      manual=manual, training=metrics["fs_reg"])
original_query = eae.fs_query.value
eae.fs_query.value = original_query + 1.0
loss_q, metrics_q = eae.compute_loss_and_metrics(rng, obs, actions, train=False)
act_q = eae.sample_actions(rng, obs_plain, noise=noise)
pred_q = eae.predict_effects(obs_plain, actions)
eae.fs_query.value = original_query
check("T2_queries_do_not_touch_actions",
      jnp.array_equal(metrics_q["fm_loss"], metrics["fm_loss"]) and jnp.array_equal(act_q, act_eae),
      act_diff=jnp.max(jnp.abs(act_q - act_eae)), pred_change=jnp.mean(jnp.abs(pred_q - pred)))
pred_other = eae.predict_effects(obs_plain, actions[:, ::-1])
check("T2_prediction_depends_on_actions", jnp.mean(jnp.abs(pred_other - pred)) > 1e-4,
      change=jnp.mean(jnp.abs(pred_other - pred)))
# the action-agnostic baseline must not see the chunk
agn_cfg, agn = make_model("agnostic")
pred_a = agn.predict_effects(obs_plain, actions)
pred_a2 = agn.predict_effects(obs_plain, actions[:, ::-1])
check("T2_agnostic_ignores_actions", jnp.array_equal(pred_a, pred_a2), diff=jnp.max(jnp.abs(pred_a - pred_a2)))
del agn

# T3
def aux_only(model):
    loss, m = model.compute_loss_and_metrics(rng, obs, actions, train=True)
    return jnp.mean(loss) - m["fm_loss"]


grads = nnx.grad(aux_only)(eae)
flat = {"/".join(map(str, k)): v for k, v in flax.traverse_util.flatten_dict(grads.to_pure_dict()).items()}
groups = {
    "fs_query": [k for k in flat if k.startswith("fs_query")],
    "fs_out": [k for k in flat if k.startswith("fs_out")],
    "action_expert": [k for k in flat if "llm" in k and "_1" in k],
    "vlm_backbone": [k for k in flat if "llm" in k and "_1" not in k and "embedder" not in k],
    "siglip": [k for k in flat if "/img/" in k or k.startswith("PaliGemma/img")],
    "action_in_proj": [k for k in flat if k.startswith("action_in_proj")],
}
norms = {g: float(jnp.sqrt(sum(jnp.sum(jnp.square(flat[k].astype(jnp.float32))) for k in ks)))
         for g, ks in groups.items() if ks}
check("T3_aux_gradients_reach_all", all(v > 0 for v in norms.values()) and len(norms) == len(groups), **norms)
nograd = {k for k in flat if k.startswith("action_out_proj")}
out_norm = float(jnp.sqrt(sum(jnp.sum(jnp.square(flat[k].astype(jnp.float32))) for k in nograd)))
check("T3_aux_no_grad_to_action_out_proj", out_norm == 0.0, norm=out_norm)

out = Path(__file__).resolve().parent / "t_model_results.json"
out.write_text(json.dumps(results, indent=2))
print("ALL PASS" if all(r["passed"] for r in results.values()) else "SOME FAILED")
