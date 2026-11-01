"""Inference-only language guidance; original Pi0 weights and transforms.

The null branch removes only the instruction through the native tokenizer;
images, robot state, sampling noise and Euler schedule stay identical.
"""
import math

import flax.nnx as nnx
import jax
import jax.numpy as jnp

from openpi.models import model as base
from openpi.models.pi0 import make_attn_mask


class LanguageCFG(nnx.Module):
    def __init__(self, model, scale=1.5, real_dims=14):
        if not math.isfinite(scale) or scale < 0:
            raise ValueError('CFG scale must be finite and nonnegative')
        self.policy_model = model
        self.scale = float(scale)
        self.real_dims = min(int(real_dims), model.action_dim)
        if self.real_dims < 1:
            raise ValueError('At least one real action dimension is required')

    def _prefill(self, observation):
        m = self.policy_model
        tokens, mask, ar = m.embed_prefix(observation)
        _, kv = m.PaliGemma.llm([tokens, None], mask=make_attn_mask(mask, ar),
                               positions=jnp.cumsum(mask, axis=1)-1)
        return mask, kv

    def _velocity(self, observation, actions, time, cache):
        m = self.policy_model
        prefix_mask, kv = cache
        suffix, mask, ar, cond = m.embed_suffix(observation, actions, time)
        prefix_attn = jnp.broadcast_to(prefix_mask[:, None, :],
            (actions.shape[0], suffix.shape[1], prefix_mask.shape[1]))
        attn = jnp.concatenate([prefix_attn, make_attn_mask(mask, ar)], axis=-1)
        positions = jnp.sum(prefix_mask, axis=-1)[:, None]+jnp.cumsum(mask, axis=-1)-1
        (_, hidden), _ = m.PaliGemma.llm([None, suffix], mask=attn,
            positions=positions, kv_cache=kv, adarms_cond=[None, cond])
        return m.action_out_proj(hidden[:, -m.action_horizon:])

    def sample_actions(self, rng, observation, null_observation, *, noise, num_steps=10):
        if self.scale == 1.0:
            # Exact untouched path at the no-guidance control.
            return self.policy_model.sample_actions(rng, observation, noise=noise, num_steps=num_steps)
        if self.scale == 0.0:
            return self.policy_model.sample_actions(rng, null_observation, noise=noise, num_steps=num_steps)
        observation = base.preprocess_observation(None, observation, train=False)
        null_observation = base.preprocess_observation(None, null_observation, train=False)
        positive, negative = self._prefill(observation), self._prefill(null_observation)
        dt = -1.0/num_steps
        def step(carry):
            actions, time = carry
            times = jnp.broadcast_to(time, (actions.shape[0],))
            vc = self._velocity(observation, actions, times, positive)
            vn = self._velocity(null_observation, actions, times, negative)
            # Only executable coordinates are guided. Padded coordinates follow
            # the conditional policy, never becoming an auxiliary control knob.
            velocity = vc.at[..., :self.real_dims].set(
                vn[..., :self.real_dims]+self.scale*(vc[..., :self.real_dims]-vn[..., :self.real_dims]))
            return actions+dt*velocity, time+dt
        return jax.lax.while_loop(lambda c:c[1] >= -dt/2, step, (noise, 1.0))[0]
