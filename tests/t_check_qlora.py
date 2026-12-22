#!/usr/bin/env python3
"""Q1-Q4 check-only LoRA (variant check_qlora: ck_lora_rank) on one GPU with base pi05 weights and random inputs.

Q1 policy untouched: FM loss and sampled actions equal the upstream model's, also after randomizing the LoRA.
Q2 token mask:      in the check pass, the LoRA changes the query tokens' outputs and not the chunk tokens'; with the
                    LoRA's B factors zeroed the check outputs equal those of the same model without LoRA.
Q3 check outputs:   depend on the LoRA; batched candidates equal one-at-a-time scoring; shared-prefix best-of-n
                    candidates equal separate sampling.
Q4 gradients:       the check losses reach the LoRA (attention and MLP) and the queries/head, and not action_out_proj
                    (the frozen base weights also get query gradients; the Stage A freeze filter keeps them fixed).
"""
import dataclasses
import json
from pathlib import Path
import sys
import zlib

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "training"))
import eae_config  # noqa: E402

eae_config.prepare_imports()

import einops  # noqa: E402
import flax.nnx as nnx  # noqa: E402
import flax.traverse_util  # noqa: E402
import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402
import numpy as np  # noqa: E402

from openpi.models import model as _model  # noqa: E402
from openpi.models import pi0  # noqa: E402
import openpi.shared.nnx_utils as nnx_utils  # noqa: E402
from openpi.training import weight_loaders  # noqa: E402

B = 2
results = {}


def check(name, ok, **info):
    results[name] = dict(passed=bool(ok), **{k: float(v) if np.ndim(v) == 0 else v for k, v in info.items()})
    print(name, "PASS" if ok else "FAIL", info, flush=True)


def make_model(variant):
    _, cfg = eae_config.build_config(variant=variant, exp_name="t")
    model = cfg.model.create(jax.random.key(1))
    state = nnx.state(model)
    params = weight_loaders._merge_params(BASE, state.to_pure_dict(), missing_regex=".*lora.*|fs_.*|ck_.*")
    state.replace_by_pure_dict(jax.tree.map(jnp.asarray, params))
    nnx.update(model, state)
    return cfg.model, model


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
    labels = jnp.array([[1.0, 0.3, 1.0, 1.0, 1.0, 0.0], [0.0, 0.0, 0.0, 0.0, 1.0, 0.0]])
    obs = dataclasses.replace(obs, ck_labels=labels)
    actions = jnp.cumsum(0.05 * jax.random.normal(next(keys), act_spec.shape), axis=1)
    return obs, actions


def lora_params(model):
    return flax.traverse_util.flatten_dict(nnx.state(model, nnx_utils.PathRegex(".*lora.*")).to_pure_dict())


def set_lora(model, fn):
    state = nnx.state(model, nnx_utils.PathRegex(".*lora.*"))
    flat = flax.traverse_util.flatten_dict(state.to_pure_dict())
    flat = {k: fn(k, v) for k, v in flat.items()}
    state.replace_by_pure_dict(flax.traverse_util.unflatten_dict(flat))
    nnx.update(model, state)


def suffix_outputs(model, obs, actions):
    """All action-expert outputs (chunk and query tokens) of the check pass, as Pi0._query_outputs."""
    obs = _model.preprocess_observation(None, obs, train=False)
    prefix_tokens, prefix_mask, prefix_ar_mask = model.embed_prefix(obs)
    _, kv = model.PaliGemma.llm([prefix_tokens, None], mask=pi0.make_attn_mask(prefix_mask, prefix_ar_mask),
                                positions=jnp.cumsum(prefix_mask, axis=1) - 1)
    suffix_tokens, suffix_mask, suffix_ar_mask, adarms = model.embed_suffix(
        None, actions, jnp.zeros((actions.shape[0],), jnp.float32), ck_queries=True)
    mask = jnp.concatenate([einops.repeat(prefix_mask, "b p -> b s p", s=suffix_tokens.shape[1]),
                            pi0.make_attn_mask(suffix_mask, suffix_ar_mask)], axis=-1)
    positions = jnp.sum(prefix_mask, axis=-1)[:, None] + jnp.cumsum(suffix_mask, axis=-1) - 1
    q = model.ck_query.value.shape[0]
    lora_mask = [None, jnp.zeros(suffix_mask.shape, jnp.float32).at[:, -q:].set(1.0)]
    (_, out), _ = model.PaliGemma.llm([None, suffix_tokens], mask=mask, positions=positions, kv_cache=kv,
                                      adarms_cond=[None, adarms], lora_mask=lora_mask)
    return out[:, :-q], out[:, -q:]


BASE = _model.restore_params(str(eae_config.CONTROL / "assets" / "pi05_base_official_jax" / "params"),
                             restore_type=np.ndarray)
base_cfg, base = make_model("base")
_, q_cfg = eae_config.build_config(variant="check_qlora", exp_name="t")
obs, actions = random_batch(q_cfg.model, jax.random.key(3))
obs_plain = dataclasses.replace(obs, ck_cf_tokenized_prompt=None, ck_cf_tokenized_prompt_mask=None,
                                ck_other_actions=None, ck_labels=None)
rng = jax.random.key(5)
noise = jax.random.normal(jax.random.key(9), actions.shape)
fm_base = base.compute_loss(rng, obs_plain, actions, train=False)
act_base = base.sample_actions(rng, obs_plain, noise=noise)
del base

_, qm = make_model("check_qlora")
# a trained-looking LoRA: larger B factors than the init (normal 0.01) so that its effect is clearly visible
set_lora(qm, lambda k, v: v + 0.05 * jax.random.normal(jax.random.key(zlib.crc32(str(k).encode())), v.shape, v.dtype))

# Q1
fm_q = qm.compute_loss(rng, obs_plain, actions, train=False)
act_q = qm.sample_actions(rng, obs_plain, noise=noise)
loss_q, metrics_q = qm.compute_loss_and_metrics(rng, obs, actions, train=False)
check("Q1_fm_loss_equal", jnp.array_equal(fm_q, fm_base), max_diff=jnp.max(jnp.abs(fm_q - fm_base)))
check("Q1_metric_fm_equal", jnp.allclose(metrics_q["fm_loss"], jnp.mean(fm_base), rtol=1e-6),
      **{k: v for k, v in metrics_q.items() if k != "fm_loss"})
check("Q1_sample_equal", jnp.array_equal(act_q, act_base), max_diff=jnp.max(jnp.abs(act_q - act_base)))

# Q2
chunk_on, query_on = suffix_outputs(qm, obs_plain, actions)
saved = lora_params(qm)
set_lora(qm, lambda k, v: jnp.zeros_like(v) if k[-1].endswith("lora_b") else v)
chunk_off, query_off = suffix_outputs(qm, obs_plain, actions)
check("Q2_chunk_tokens_untouched", jnp.array_equal(chunk_on, chunk_off), max_diff=jnp.max(jnp.abs(chunk_on - chunk_off)))
check("Q2_query_tokens_changed", jnp.mean(jnp.abs(query_on.astype(jnp.float32) - query_off.astype(jnp.float32))) > 1e-3,
      change=jnp.mean(jnp.abs(query_on.astype(jnp.float32) - query_off.astype(jnp.float32))))
cands = jnp.stack([actions, actions[:, ::-1], jnp.zeros_like(actions)], axis=1)
out_zero = qm.check_chunks(obs_plain, cands)
qm.ck_lora = False  # no lora_mask: the token-masked LoRA is skipped, i.e. variant `check` with these ck_* weights
out_plain = qm.check_chunks(obs_plain, cands)
qm.ck_lora = True
check("Q2_zero_lora_equals_no_lora", jnp.array_equal(out_zero, out_plain), max_diff=jnp.max(jnp.abs(out_zero - out_plain)))
set_lora(qm, lambda k, v: saved[k])

# Q3
out = qm.check_chunks(obs_plain, cands)
check("Q3_depends_on_lora", jnp.mean(jnp.abs(out - out_zero)) > 1e-3, change=jnp.mean(jnp.abs(out - out_zero)))
single = jnp.stack([qm.check_chunks(obs_plain, cands[:, i : i + 1])[:, 0] for i in range(3)], axis=1)
check("Q3_batched_equals_single", jnp.allclose(out, single, atol=5e-2), max_diff=jnp.max(jnp.abs(out - single)))
noise_n = jnp.stack([noise, jax.random.normal(jax.random.key(10), noise.shape)], axis=1)
acts_n, out_n = qm.sample_and_check(obs_plain, noise_n)
sep = jnp.stack([qm.sample_actions(rng, obs_plain, noise=noise_n[:, i]) for i in range(2)], axis=1)
check("Q3_shared_prefix_sampling_matches", jnp.allclose(acts_n, sep, atol=2e-2), max_diff=jnp.max(jnp.abs(acts_n - sep)))
out_sep = qm.check_chunks(obs_plain, acts_n)
check("Q3_shared_prefix_check_matches", jnp.allclose(out_n, out_sep, atol=2e-2), max_diff=jnp.max(jnp.abs(out_n - out_sep)))


# Q4
def aux_only(model):
    loss, m = model.compute_loss_and_metrics(rng, obs, actions, train=True)
    return jnp.mean(loss) - m["fm_loss"]


subset = nnx_utils.PathRegex(".*(ck_|lora|action_out_proj).*")
grads = nnx.grad(aux_only, argnums=nnx.DiffState(0, subset))(qm)
flat = {"/".join(map(str, k)): v for k, v in flax.traverse_util.flatten_dict(grads.to_pure_dict()).items()}
norm = lambda ks: float(jnp.sqrt(sum(jnp.sum(jnp.square(flat[k].astype(jnp.float32))) for k in ks)))
groups = {
    "ck_query": [k for k in flat if k.startswith("ck_query")],
    "ck_out": [k for k in flat if k.startswith("ck_out")],
    "lora_attn": [k for k in flat if "/attn/" in k and "lora" in k],
    "lora_mlp": [k for k in flat if "/mlp_1/" in k and "lora" in k],
}
norms = {g: norm(ks) for g, ks in groups.items()}
check("Q4_grads_reach_lora_and_heads", all(v > 0 for v in norms.values()) and all(groups.values()), **norms,
      lora_tensors=len(groups["lora_attn"]) + len(groups["lora_mlp"]))
out_keys = [k for k in flat if k.startswith("action_out_proj")]
check("Q4_no_grad_to_action_out_proj", out_keys and norm(out_keys) == 0.0, norm=norm(out_keys))

out_path = Path(__file__).resolve().parent / "t_check_qlora_results.json"
out_path.write_text(json.dumps(results, indent=2))
print("ALL PASS" if all(r["passed"] for r in results.values()) else "SOME FAILED")
