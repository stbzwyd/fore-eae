#!/usr/bin/env python3
"""P1–P7: PCC equivalence, consistency, masks, gradients, SGD and padding invariance.

Uses the immutable B0 30000-step weights, deterministic random inputs and one GPU.
The old t_check.py C1–C3 suite is the separate registered legacy-equivalence guard.
"""
import dataclasses
import json
import os
from pathlib import Path
import sys
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "training"))
import eae_config

eae_config.prepare_imports()

import flax.nnx as nnx
import flax.traverse_util
import jax
import jax.numpy as jnp
import numpy as np
import optax

from openpi.models import model as _model
from openpi.models import pi0
from openpi.shared import nnx_utils
from openpi.training import weight_loaders

B = 2
RESULTS = {}
OUT = Path(__file__).with_name("t_pcc_results.json")
RNG = jax.random.key(5)


def check(name, passed, **info):
    def plain(value):
        if isinstance(value, dict):
            return {k: plain(v) for k, v in value.items()}
        if isinstance(value, (list, tuple)):
            return [plain(v) for v in value]
        if hasattr(value, "dtype"):
            value = np.asarray(value)
            return value.item() if value.ndim == 0 else value.tolist()
        return value

    RESULTS[name] = dict(passed=bool(passed), **plain(info))
    payload = json.dumps(RESULTS, indent=2) + "\n"
    temporary = OUT.with_name(OUT.name + f".tmp.{os.getpid()}")
    with temporary.open("w") as stream:
        stream.write(payload)
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temporary, OUT)
    print(name, "PASS" if passed else "FAIL", plain(info), flush=True)


def random_batch(cfg):
    obs_spec, act_spec = cfg.inputs_spec(batch_size=B)
    keys = iter(jax.random.split(jax.random.key(3), 32))

    def make(spec):
        if spec.dtype == jnp.float32:
            return jax.random.uniform(next(keys), spec.shape, minval=-1.0, maxval=1.0)
        if spec.dtype == jnp.int32:
            return jax.random.randint(next(keys), spec.shape, 0, 2048)
        return jnp.ones(spec.shape, spec.dtype)

    obs = jax.tree.map(make, obs_spec)
    obs = dataclasses.replace(obs, ck_labels=jnp.array([[1, .3, 1, 1, 1, 1], [1, .5, 0, 1, 1, 2]], jnp.float32))
    actions = jnp.cumsum(.05 * jax.random.normal(next(keys), act_spec.shape), axis=1)
    return obs, actions


def pc_forward(model, observation, actions):
    """Call the production PCC routine with the same joint FM pass; skip unrelated check-head passes."""
    _, noise_rng, time_rng = jax.random.split(RNG, 3)
    obs = _model.preprocess_observation(None, observation, train=False)
    noise = jax.random.normal(noise_rng, actions.shape)
    time = jax.random.beta(time_rng, 1.5, 1, actions.shape[:-2]) * .999 + .001
    t = time[..., None, None]
    noisy, target = t * noise + (1 - t) * actions, noise - actions
    prefix, pmask, par = model.embed_prefix(obs)
    suffix, smask, sar, adarms = model.embed_suffix(obs, noisy, time)
    mask = jnp.concatenate([pmask, smask], axis=1)
    (_, hidden), _ = model.PaliGemma.llm(
        [prefix, suffix], mask=pi0.make_attn_mask(mask, jnp.concatenate([par, sar])),
        positions=jnp.cumsum(mask, axis=1) - 1, adarms_cond=[None, adarms],
    )
    prediction = model.action_out_proj(hidden[:, -model.action_horizon:])
    fm = jnp.mean(jnp.square(prediction - target), axis=-1)
    pc, metrics = model._pc_loss(obs, prefix, pmask, par, suffix, smask, sar, adarms, target, fm, v_t=prediction)
    return jnp.mean(pc), jnp.mean(fm), metrics


def p7_true_side_gradients():
    """Exercise the production reducer without constructing or loading a policy."""
    labels = jnp.array([[1, 0, 0, 1, 1, 1], [1, 0, 0, 1, 1, 2]], jnp.float32)
    shape = (2, 3, 32)
    target = jnp.zeros(shape, jnp.float32)
    signs = jnp.where(jnp.arange(32) % 2, -1.0, 1.0)
    true_v = jnp.broadcast_to(signs * .2, shape)
    cf_v = jnp.full(shape, .05, jnp.float32)
    cases = {}

    def zero(value):
        return bool(jnp.array_equal(value, jnp.zeros_like(value)))

    def gradients(sg_true, ratio, true=true_v, cf=cf_v, current_labels=labels):
        config = SimpleNamespace(ck_pc_action_dims=14, ck_pc_ratio=ratio,
                                 ck_pc_sg_true=sg_true, ck_pc_codes=(1, 2, 3, 5))
        def loss(v, alternative):
            pc, _ = pi0.Pi0._pc_from_velocities(config, current_labels, v, alternative, target)
            return jnp.sum(pc)
        return loss(true, cf), jax.grad(loss, argnums=(0, 1))(true, cf)

    for ratio in (0.0, 1.0, 3.0):
        expected_true = jnp.zeros_like(true_v).at[..., :14].set(
            (1.0 + ratio) * 2.0 * true_v[..., :14] / (shape[1] * 14))
        expected_cf = jnp.zeros_like(cf_v).at[..., :14].set(-2.0 * cf_v[..., :14] / (shape[1] * 14))
        loss_sg, (grad_sg, cf_grad_sg) = gradients(True, ratio)
        loss_ns, (grad_ns, cf_grad_ns) = gradients(False, ratio)
        max_error = float(jnp.max(jnp.abs(grad_ns - expected_true)))
        cases[f"active_ratio_{ratio:g}"] = dict(
            passed=bool(loss_ns > 0 and jnp.array_equal(loss_sg, loss_ns) and zero(grad_sg)
                        and jnp.allclose(grad_ns, expected_true, rtol=1e-6, atol=1e-8)
                        and jnp.allclose(cf_grad_ns, expected_cf, rtol=1e-6, atol=1e-8)
                        and jnp.array_equal(cf_grad_sg, cf_grad_ns)
                        and jnp.min(grad_ns[..., :14]) < 0 and jnp.max(grad_ns[..., :14]) > 0),
            loss=float(loss_ns), true_gradient_max_error=max_error,
            stopped_true_gradient_is_zero=zero(grad_sg),
            true_gradient_min=float(jnp.min(grad_ns)), true_gradient_max=float(jnp.max(grad_ns)))
        padded_true, padded_cf = true_v.at[..., 14:].add(100.0), cf_v.at[..., 14:].subtract(100.0)
        loss_pad, (grad_pad, cf_grad_pad) = gradients(False, ratio, padded_true, padded_cf)
        cases[f"padding_ratio_{ratio:g}"] = dict(passed=bool(
            jnp.array_equal(loss_pad, loss_ns) and jnp.array_equal(grad_pad, grad_ns)
            and jnp.array_equal(cf_grad_pad, cf_grad_ns)
            and zero(grad_pad[..., 14:]) and zero(cf_grad_pad[..., 14:])))

    for sg_true in (True, False):
        loss, grads = gradients(sg_true, 1.0, cf=jnp.full(shape, 5.0, jnp.float32))
        cases[f"inactive_sg_{sg_true}"] = dict(passed=bool(loss == 0 and all(zero(g) for g in grads)))
        for kind, valid in ((4, 1), (1, 0)):
            masked = labels.at[:, 5].set(kind).at[:, 3].set(valid)
            loss, grads = gradients(sg_true, 1.0, current_labels=masked)
            cases[f"masked_kind_{kind}_valid_{valid}_sg_{sg_true}"] = dict(
                passed=bool(loss == 0 and all(zero(g) for g in grads)))
    return dict(passed=all(case["passed"] for case in cases.values()), cases=cases)


def main():
    _, training_cfg = eae_config.build_config(variant="check", exp_name="t_pcc")
    cfg = training_cfg.model
    model = cfg.create(jax.random.key(1))
    base_path = (eae_config.CONTROL / "checkpoints/pi05_aloha_full_base" /
                 "robotwin2_clean50x50_seed42_50k/30000/params")
    base = _model.restore_params(str(base_path), restore_type=np.ndarray)
    state = nnx.state(model)
    merged = weight_loaders._merge_params(base, state.to_pure_dict(), missing_regex=".*lora.*|fs_.*|ck_.*")
    state.replace_by_pure_dict(jax.tree.map(jnp.asarray, merged))
    nnx.update(model, state)
    del base, merged, state
    obs, actions = random_batch(cfg)
    evaluate = nnx_utils.module_jit(model.compute_loss_and_metrics, static_argnames=("train",))

    # P1: kind labels are observationally inert while PCC is disabled.
    zero_kind = dataclasses.replace(obs, ck_labels=obs.ck_labels.at[:, 5].set(0))
    loss_off, metrics_off = evaluate(RNG, zero_kind, actions, train=False)
    for kind in (1, 2, 3):
        changed = dataclasses.replace(obs, ck_labels=obs.ck_labels.at[:, 5].set(kind))
        loss, metrics = evaluate(RNG, changed, actions, train=False)
        check(f"P1_disabled_kind_{kind}_equal", jnp.array_equal(loss, loss_off) and
              metrics.keys() == metrics_off.keys() and
              all(jnp.array_equal(metrics[k], metrics_off[k]) for k in metrics),
              max_loss_diff=jnp.max(jnp.abs(loss-loss_off)))

    # P2: replacing the prompt with itself exactly repeats the policy's joint forward.
    model.ck_pc_w = 1.0
    evaluate_pc = nnx_utils.module_jit(model.compute_loss_and_metrics, static_argnames=("train",))
    same = dataclasses.replace(obs, ck_cf_tokenized_prompt=obs.tokenized_prompt,
                               ck_cf_tokenized_prompt_mask=obs.tokenized_prompt_mask,
                               ck_labels=obs.ck_labels.at[:, 5].set(1))
    _, metrics = evaluate_pc(RNG, same, actions, train=False)
    relative = jnp.abs(metrics["pc_e_cf"]-metrics["pc_e_true"])/jnp.maximum(metrics["pc_e_true"], 1e-12)
    check("P2_same_prompt_consistent", relative <= 1e-3 and jnp.abs(metrics["pc_logratio"]) <= 1e-3,
          relative_error=relative, logratio=metrics["pc_logratio"],
          e_true=metrics["pc_e_true"], e_cf=metrics["pc_e_cf"])

    # P3: ineligible kind cannot contribute a loss despite executing the second pass.
    masked = dataclasses.replace(obs, ck_labels=obs.ck_labels.at[:, 5].set(4))
    loss_masked, metrics_masked = evaluate_pc(RNG, masked, actions, train=False)
    check("P3_other_step_masked", jnp.array_equal(loss_masked, loss_off) and metrics_masked["pc_frac"] == 0,
          max_loss_diff=jnp.max(jnp.abs(loss_masked-loss_off)), pc_frac=metrics_masked["pc_frac"])

    # P6 uses the production reduction directly: padding changes cannot satisfy the PCC margin.
    model.ck_pc_action_dims = 14
    target = jnp.zeros_like(actions)
    true_v, cf_v = jnp.full_like(actions, .2), jnp.full_like(actions, .1)
    pc_before, met_before = model._pc_from_velocities(obs.ck_labels, true_v, cf_v, target)
    pc_padded, met_padded = model._pc_from_velocities(
        obs.ck_labels, true_v.at[..., 14:].add(100.0), cf_v.at[..., 14:].add(100.0), target)
    pc_real, met_real = model._pc_from_velocities(
        obs.ck_labels, true_v, cf_v.at[..., :14].add(100.0), target)
    check("P6_real_coordinate_invariance",
          jnp.array_equal(pc_before, pc_padded) and
          jnp.array_equal(met_before["pc_logratio"], met_padded["pc_logratio"]) and
          not jnp.array_equal(pc_before, pc_real) and
          not jnp.array_equal(met_before["pc_logratio"], met_real["pc_logratio"]),
          pc_before=pc_before, pc_padded=pc_padded, pc_real=pc_real,
          logratio_before=met_before["pc_logratio"], logratio_padded=met_padded["pc_logratio"],
          logratio_real=met_real["pc_logratio"])
    check("P7_true_side_gradients", **p7_true_side_gradients())
    # P1–P5 retain their original all-coordinate/default-configuration acceptance definition.
    model.ck_pc_action_dims = 0
    # Frozen module_jit snapshots must not retain the initial 3B-parameter state during full-parameter SGD.
    del evaluate, evaluate_pc

    # P4: representative attention weights from both streams plus the complete embeddings/output/check heads.
    # The representative filter avoids holding a second full 3B-parameter gradient tree alongside the SGD test.
    subset = nnx_utils.PathRegex(".*(ck_|q_einsum|embedder|action_out_proj).*")

    @nnx.jit
    def pc_gradients(m):
        return nnx.grad(lambda inner: pc_forward(inner, obs, actions)[0],
                        argnums=nnx.DiffState(0, subset))(m)

    grads = pc_gradients(model)
    flat = {"/".join(map(str, k)): v for k, v in flax.traverse_util.flatten_dict(grads.to_pure_dict()).items()}
    groups = {
        "action_expert": [k for k in flat if "llm" in k and "_1" in k],
        "vlm_backbone": [k for k in flat if "llm" in k and "_1" not in k and "embedder" not in k],
        "action_out_proj": [k for k in flat if k.startswith("action_out_proj")],
        "ck_query": [k for k in flat if k.startswith("ck_query")],
        "ck_out": [k for k in flat if k.startswith("ck_out")],
    }
    norms = {name: float(jnp.sqrt(sum(jnp.sum(jnp.square(flat[k].astype(jnp.float32))) for k in keys)))
             for name, keys in groups.items()}
    check("P4_policy_gradients", all(groups.values()) and all(norms[k] > 0 for k in
          ("action_expert", "vlm_backbone", "action_out_proj")) and norms["ck_query"] == norms["ck_out"] == 0,
          **norms)
    del grads, flat, pc_gradients
    jax.clear_caches()

    # P5: all model parameters receive the unmodified pc+fm objective; check-head gradients remain zero.
    optimizer = nnx.Optimizer(model, optax.sgd(1e-5))

    @nnx.jit
    def train_step(m, opt):
        def objective(inner):
            pc, fm, diagnostics = pc_forward(inner, obs, actions)
            return pc+fm, diagnostics

        (loss, diagnostics), gradients = nnx.value_and_grad(objective, has_aux=True)(m)
        opt.update(gradients)
        return loss, diagnostics

    trace = []
    for step in range(1, 21):
        loss, diagnostics = train_step(model, optimizer)
        record = dict(step=step, loss=float(loss), **{k: float(v) for k, v in diagnostics.items()})
        trace.append(record)
        print("P5_step", json.dumps(record), flush=True)
    ratios = [r["pc_logratio"] for r in trace]
    check("P5_sgd_direction", ratios[-1] > ratios[0], first=ratios[0], last=ratios[-1],
          monotonic_non_decreasing=all(b >= a for a, b in zip(ratios, ratios[1:])), trace=trace)
    print("ALL PASS" if all(r["passed"] for r in RESULTS.values()) else "SOME FAILED", flush=True)
    if not all(r["passed"] for r in RESULTS.values()):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
