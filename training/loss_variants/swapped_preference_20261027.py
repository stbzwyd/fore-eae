"""Bidirectional instruction-swap preference using FM-error surrogates.

No exact action likelihood or novelty claim is made. The frozen reference and
winner SFT anchor do not mathematically prohibit all loser-error inflation.
"""
import jax
import jax.numpy as jnp


def masked_fm_error(velocity, target, valid_horizon, real_dims=14):
    if velocity.shape != target.shape or velocity.ndim != 3:
        raise ValueError('Expected matching [B,H,D] velocity/target')
    if valid_horizon.shape != velocity.shape[:2] or not 0 < real_dims <= velocity.shape[-1]:
        raise ValueError('Invalid real action/horizon mask')
    mask = valid_horizon[..., None] & (jnp.arange(velocity.shape[-1]) < real_dims)
    delta = jnp.where(mask, velocity-target, 0.)
    return jnp.sum(delta**2, axis=(-2, -1))/jnp.maximum(jnp.sum(mask, axis=(-2, -1)), 1)


def anchored_preference(policy_winner, policy_loser, reference_winner,
                        reference_loser, usable, *, beta=1.,
                        preference_weight=.1, winner_sft_weight=.1):
    if not (policy_winner.shape == policy_loser.shape == reference_winner.shape == reference_loser.shape):
        raise ValueError('Winner/loser errors must have equal [2,B] shape')
    if policy_winner.ndim != 2 or policy_winner.shape[0] != 2 or usable.shape != policy_winner.shape[1:]:
        raise ValueError('Expected bidirectional [2,B] errors and [B] usability')
    if beta <= 0 or preference_weight < 0 or winner_sft_weight < 0:
        raise ValueError('Invalid fixed preference coefficients')
    reference_gap = jax.lax.stop_gradient(reference_loser-reference_winner)
    policy_gap = policy_loser-policy_winner
    margin = beta*(policy_gap-reference_gap)
    weights = jnp.broadcast_to(usable[None, :], margin.shape)
    mean = lambda x: jnp.sum(jnp.where(weights, x, 0.))/jnp.maximum(jnp.sum(weights), 1)
    pref = mean(jax.nn.softplus(-margin))
    sft = mean(policy_winner)
    value = preference_weight*pref+winner_sft_weight*sft
    return value, dict(pref_loss=pref, pref_winner_sft=sft,
                      pref_policy_gap=mean(policy_gap), pref_reference_gap=mean(reference_gap),
                      pref_reward_margin=mean(margin),
                      pref_positive_margin=mean((margin > 0).astype(jnp.float32)),
                      pref_weight=jnp.asarray(preference_weight),
                      pref_sft_weight=jnp.asarray(winner_sft_weight), pref_beta=jnp.asarray(beta))
