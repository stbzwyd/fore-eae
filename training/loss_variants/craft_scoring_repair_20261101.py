"""Proposed CRAFT auxiliary scoring repair; not installed in a live launcher.

Only executed action dimensions and timesteps belonging to the labeled step
enter the score. The demonstrated FM loss is intentionally outside this helper.
An adopting version must change all auxiliary call sites together, record a new
recipe, and rerun its technical checks. Existing pinned CRAFT code is untouched.
"""
from __future__ import annotations

import jax.numpy as jnp


def masked_executed_mean(values, timestep_mask, *, action_dims: int = 14):
    """Mean over selected physical coordinates and retained timesteps.

    Shapes are (..., H, D) and (..., H); zero retained steps produce zero.
    D may include padded coordinates. Static shape validation works under jit.
    """
    if values.ndim < 2 or values.shape[:-1] != timestep_mask.shape:
        raise ValueError("Expected values (..., H, D) and matching mask (..., H)")
    if not 0 < action_dims <= values.shape[-1]:
        raise ValueError("Invalid number of executed action dimensions")
    mask = jnp.asarray(timestep_mask, dtype=values.dtype)
    per_timestep = jnp.mean(values[..., :action_dims], axis=-1)
    return jnp.sum(per_timestep * mask, axis=-1) / jnp.maximum(
        jnp.sum(mask, axis=-1), jnp.asarray(1, dtype=values.dtype)
    )


def masked_executed_mse(prediction, target, timestep_mask, *, action_dims: int = 14):
    if prediction.shape != target.shape:
        raise ValueError("Prediction and target shapes must match")
    # Slice before squaring: padded values cannot contaminate the result even
    # if very large. The all-masked case is defined for finite model outputs.
    error = jnp.square(prediction[..., :action_dims] - target[..., :action_dims])
    return masked_executed_mean(error, timestep_mask, action_dims=action_dims)


def executed_skill_score(prediction, target_velocity, demonstrated_actions,
                         timestep_mask, *, action_dims: int = 14):
    """CRAFT normalized score with matching dimensions and time support."""
    if prediction.shape != demonstrated_actions.shape:
        raise ValueError("Actions and velocity predictions must have matching shape")
    error = masked_executed_mse(prediction, target_velocity, timestep_mask,
                               action_dims=action_dims)
    scale = 1 + masked_executed_mean(jnp.square(demonstrated_actions[..., :action_dims]),
                                    timestep_mask, action_dims=action_dims)
    return -error / scale
