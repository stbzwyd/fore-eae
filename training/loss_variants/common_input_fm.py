"""One-step, correct-endpoint supervision at a shared noisy action input.

This experimental primitive does not alter any model, loader, or running queue.
``mode='paired'`` is the matched positive-pair FM control. ``mode='common'``
changes only the noisy-input coupling, retaining the same two positive endpoints,
noise, time, masks, and number of policy forwards. Both modes use the identical
endpoint loss, i.e. t**2-weighted velocity FM error. The caller must keep its
ordinary FM path and pair sampling/weighting matched across experimental arms.

Important limitations:
* A valid input pair requires verified identical complete policy conditioning
  after preprocessing, plus two independently executed expert positive action
  chunks in the same normalized model coordinates. Caption equality or qpos
  equality alone is insufficient; shifted later sibling suffixes are invalid.
  The data adapter must separately record ``physical_scope`` provenance. Equal
  policy observations do not prove equality of unrecorded qvel/full rotations;
  a strong physical-counterfactual claim requires independent full-state evidence.
* Shared-anchor target correction is an endpoint/corruption auxiliary objective,
  not an unbiased flow-matching estimator for a new stochastic interpolant.
  There is no new supervision information or rollout-improvement guarantee.
* The overlap gate measures the SUM across all active H x real_dims coordinates;
  an RMS would incorrectly hide high-dimensional mean separation.

The returned arrays are JAX pytrees. ``mode`` and ``real_dims`` should be static
when jitting the preparation function. Inputs must be finite; time endpoints 0
and 1 are supported. ``anchor[b]`` must be 0 (A) or 1 (B); invalid choices safely
fall back to paired FM and are excluded from eligibility.
"""
from __future__ import annotations

from typing import NamedTuple

import jax.numpy as jnp


class PairFlowInputs(NamedTuple):
    actions_a: jnp.ndarray
    actions_b: jnp.ndarray
    noisy_a: jnp.ndarray
    noisy_b: jnp.ndarray
    target_velocity_a: jnp.ndarray
    target_velocity_b: jnp.ndarray
    coordinate_mask: jnp.ndarray
    time: jnp.ndarray
    anchor: jnp.ndarray
    eligible_pair: jnp.ndarray
    active_pair: jnp.ndarray
    overlap_sq: jnp.ndarray
    expert_target_separation_sq: jnp.ndarray


def _array(value, shape, name, dtype=None):
    value = jnp.asarray(value, dtype=dtype)
    if value.shape != shape:
        raise ValueError(f"{name} must have shape {shape}, got {value.shape}")
    return value


def prepare_pair_inputs(
    actions_a,
    actions_b,
    noise,
    time,
    *,
    anchor,
    valid_horizon_mask=None,
    valid_pair=None,
    real_dims: int = 14,
    mode: str = "common",
    min_time: float = 0.5,
    max_overlap_sq: float = 4.0,
    min_target_separation_sq: float = 1e-12,
) -> PairFlowInputs:
    """Prepare diagonal control or same-input correct-target intervention.

    All action/noise arrays are [B,H,D]; one shared noise tensor is used for both
    expert branches. ``valid_horizon_mask`` is [B,H] and must exclude beyond-step
    or endpoint-held tail positions from the paired auxiliary. ``valid_pair``
    gates the intervention, not the fact that the two separate branches are
    individually valid positive examples. Unqualified rows retain diagonal FM.

    With x_j=t*noise+(1-t)*a_j, the cross velocity target for instruction i is
        u_i = (noise-a_i) + ((1-t)/t)*(a_j-a_i)
    and x_j-t*u_i == a_i. Computing the correction in this form avoids
    cancellation in (x_j-a_i)/t. A safe denominator prevents NaNs in inactive
    t=0 rows; such rows always retain the original diagonal target.
    """
    if mode not in ("paired", "common"):
        raise ValueError("mode must be 'paired' or 'common'")
    actions_a = jnp.asarray(actions_a)
    if actions_a.ndim != 3 or min(actions_a.shape) < 1:
        raise ValueError("actions_a must be a nonempty [B,H,D] array")
    batch, horizon, dims = actions_a.shape
    if not isinstance(real_dims, int) or not 0 < real_dims <= dims:
        raise ValueError("real_dims must be a positive static int no larger than D")
    if not 0 <= min_time <= 1 or max_overlap_sq < 0 or min_target_separation_sq < 0:
        raise ValueError("invalid static time/overlap/separation threshold")
    dtype = jnp.result_type(actions_a.dtype, jnp.asarray(actions_b).dtype,
                            jnp.asarray(noise).dtype, jnp.float32)
    actions_a = actions_a.astype(dtype)
    actions_b = _array(actions_b, actions_a.shape, "actions_b", dtype)
    noise = _array(noise, actions_a.shape, "noise", dtype)
    time = _array(time, (batch,), "time", dtype)
    anchor = _array(anchor, (batch,), "anchor")
    if not jnp.issubdtype(anchor.dtype, jnp.integer):
        raise ValueError("anchor must contain integer choices 0 or 1")
    horizon_mask = (jnp.ones((batch, horizon), dtype=bool) if valid_horizon_mask is None
                    else _array(valid_horizon_mask, (batch, horizon), "valid_horizon_mask", bool))
    pair_mask = (jnp.ones((batch,), dtype=bool) if valid_pair is None
                 else _array(valid_pair, (batch,), "valid_pair", bool))
    coordinate_mask = horizon_mask[..., None] & (jnp.arange(dims) < real_dims)
    delta = jnp.where(coordinate_mask, actions_a - actions_b, 0.0)
    separation_sq = jnp.sum(jnp.square(delta), axis=(-2, -1))
    t = time[:, None, None]
    safe_time = jnp.maximum(time, jnp.asarray(1e-6, dtype))
    correction_scale = (1.0 - time) / safe_time
    overlap_sq = jnp.square(correction_scale) * separation_sq
    eligible = (pair_mask & jnp.any(horizon_mask, axis=-1)
                & (anchor >= 0) & (anchor <= 1)
                & jnp.isfinite(time) & (time >= min_time) & (time <= 1.0)
                & (separation_sq > min_target_separation_sq)
                & (overlap_sq <= max_overlap_sq))
    active = eligible & (mode == "common")
    apply = active[:, None, None]
    diagonal_a = t * noise + (1.0 - t) * actions_a
    diagonal_b = t * noise + (1.0 - t) * actions_b
    base_target_a, base_target_b = noise - actions_a, noise - actions_b
    anchor_actions = jnp.where((anchor == 0)[:, None, None], actions_a, actions_b)
    common_noisy = t * noise + (1.0 - t) * anchor_actions
    correction = correction_scale[:, None, None]
    # Expert endpoints/noise/time are external targets, never model predictions.
    cross_target_a = base_target_a + correction * (anchor_actions - actions_a)
    cross_target_b = base_target_b + correction * (anchor_actions - actions_b)
    return PairFlowInputs(
        actions_a=actions_a, actions_b=actions_b,
        noisy_a=jnp.where(apply, common_noisy, diagonal_a),
        noisy_b=jnp.where(apply, common_noisy, diagonal_b),
        target_velocity_a=jnp.where(apply, cross_target_a, base_target_a),
        target_velocity_b=jnp.where(apply, cross_target_b, base_target_b),
        coordinate_mask=coordinate_mask, time=time, anchor=anchor,
        eligible_pair=eligible, active_pair=active, overlap_sq=overlap_sq,
        expert_target_separation_sq=separation_sq,
    )


def _mean(values, mask):
    mask = mask.astype(values.dtype)
    return jnp.sum(jnp.where(mask > 0, values, 0.0)) / jnp.maximum(jnp.sum(mask), 1)


def _masked_coordinate_mse(error, mask):
    # Mask before squaring so ignored nonphysical/padded values cannot inflate
    # the objective. An empty temporal window contributes exactly zero.
    error = jnp.where(mask, error, 0.0)
    count = jnp.sum(mask, axis=(-2, -1))
    return jnp.sum(jnp.square(error), axis=(-2, -1)) / jnp.maximum(count, 1)


def endpoint_loss(velocity_a, velocity_b, inputs: PairFlowInputs):
    """Return scalar endpoint loss and scalar diagnostics for actual predictions.

    For either route this equals t**2 times masked velocity MSE. Padding dims
    never contribute loss/gradient, and arbitrary error inflation in any real
    coordinate increases the correctly anchored squared loss. The returned
    diagnostics describe one-step supervision only, never policy rollout success.
    """
    velocity_a = _array(velocity_a, inputs.actions_a.shape, "velocity_a")
    velocity_b = _array(velocity_b, inputs.actions_b.shape, "velocity_b")
    t = inputs.time[:, None, None]
    endpoint_a = inputs.noisy_a - t * velocity_a
    endpoint_b = inputs.noisy_b - t * velocity_b
    error_a = _masked_coordinate_mse(endpoint_a - inputs.actions_a, inputs.coordinate_mask)
    error_b = _masked_coordinate_mse(endpoint_b - inputs.actions_b, inputs.coordinate_mask)
    per_pair = 0.5 * (error_a + error_b)
    usable = jnp.any(inputs.coordinate_mask, axis=(-2, -1))
    true_errors = 0.5 * (
        _masked_coordinate_mse(velocity_a - inputs.target_velocity_a, inputs.coordinate_mask)
        + _masked_coordinate_mse(velocity_b - inputs.target_velocity_b, inputs.coordinate_mask)
    )
    target_delta = jnp.where(
        inputs.coordinate_mask, inputs.target_velocity_a - inputs.target_velocity_b, 0.0)
    common_delta = jnp.where(
        inputs.coordinate_mask & inputs.active_pair[:, None, None], inputs.noisy_a - inputs.noisy_b, 0.0)
    metrics = {
        "correct_target_error": _mean(per_pair, usable),
        "true_correct_error_a": _mean(error_a, usable),
        "true_correct_error_b": _mean(error_b, usable),
        "velocity_target_error": _mean(true_errors, usable),
        "eligible_fraction": jnp.mean(inputs.eligible_pair.astype(jnp.float32)),
        "active_fraction": jnp.mean(inputs.active_pair.astype(jnp.float32)),
        "expert_target_separation_sq": _mean(inputs.expert_target_separation_sq, usable),
        "velocity_target_separation_sq": _mean(jnp.sum(jnp.square(target_delta), axis=(-2, -1)), usable),
        "overlap_sq": _mean(inputs.overlap_sq, usable),
        "active_correct_target_error": _mean(per_pair, usable & inputs.active_pair),
        "common_input_max_abs_diff": jnp.max(jnp.abs(common_delta)),
    }
    return metrics["correct_target_error"], metrics
