"""Instruction-free wrist KV supplement to the expanded RoboTwin bottleneck."""
import dataclasses
from pathlib import Path
import sys

import flax.nnx as nnx
from flax import traverse_util
import jax
import jax.numpy as jnp
import numpy as np

TRAINING = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TRAINING / 'scaleup_20261104'))
from scale_model import ScaleModelConfig
from craft_objective_model_20261101 import CraftObjectiveFixPi0
from craft_model_20261031 import base_model, pi0

WRISTS = ('left_wrist_0_rgb', 'right_wrist_0_rgb')
HEAD = 'base_0_rgb'


def camera_slices(obs, prefix_length):
    # embed_prefix loops over obs.images in insertion order. The three identically
    # sized images pass through the same SigLIP, followed by the state prompt.
    names = tuple(obs.images)
    if set(names) != {HEAD, *WRISTS} or len({image.shape[1:] for image in obs.images.values()}) != 1:
        raise ValueError(f'Expected three equally sized RoboTwin camera views, got {names}')
    image_length = prefix_length - obs.tokenized_prompt.shape[1]
    tokens, remainder = divmod(image_length, len(names))
    if remainder or tokens < 1:
        raise ValueError(f'Invalid prefix length {prefix_length} for {names}')
    return {name: slice(i*tokens, (i+1)*tokens) for i, name in enumerate(names)}


def wrist_kv(prefix, spans):
    return jax.tree.map(lambda leaf: jnp.concatenate([leaf[:, :, spans[name]] for name in WRISTS], axis=2), prefix)


@dataclasses.dataclass(frozen=True)
class SupplementConfig(ScaleModelConfig):
    def __post_init__(self):
        super().__post_init__()
        if self.scale_interface != 'bottleneck':
            raise ValueError('The wrist supplement requires the expanded bottleneck')

    def create(self, rng):
        return SupplementPi0(self, rngs=nnx.Rngs(rng))


@dataclasses.dataclass(frozen=True)
class SupplementWeightLoader:
    params_path: str

    def load(self, reference):
        loaded = base_model.restore_params(self.params_path, restore_type=np.ndarray)
        expected = traverse_util.flatten_dict(reference, sep='/')
        old = traverse_util.flatten_dict(loaded, sep='/')
        if set(expected) - set(old) != {'supp_alpha'} or set(old) - set(expected):
            raise ValueError(f'Invalid source parameters: {sorted(set(expected) ^ set(old))}')
        for key, value in old.items():
            if value.shape != expected[key].shape:
                raise ValueError(f'Checkpoint shape mismatch for {key}')
        from openpi.training.weight_loaders import _merge_params
        return _merge_params(dict(loaded, supp_alpha=np.asarray(0., np.float32)), reference, missing_regex='(?!)')


class SupplementPi0(CraftObjectiveFixPi0):
    def __init__(self, config, *, rngs):
        super().__init__(config, rngs=rngs)
        self.supp_alpha = nnx.Param(jnp.asarray(0., jnp.float32))

    def state_prefix(self, obs):
        if obs.craft_state_tokenized_prompt is None:
            raise ValueError('The expanded bottleneck requires its state-only prompt')
        obs = obs.replace(tokenized_prompt=obs.craft_state_tokenized_prompt,
                          tokenized_prompt_mask=obs.craft_state_tokenized_prompt_mask)
        tokens, mask, ar = self.embed_prefix(obs)
        _, kv = self.PaliGemma.llm([tokens, None], mask=pi0.make_attn_mask(mask, ar),
                                  positions=jnp.cumsum(mask, axis=1)-1)
        return tokens, mask, kv

    def _state_and_wrists(self, obs, query):
        tokens, mask, prefix = self.state_prefix(obs)
        spans = camera_slices(obs, tokens.shape[1])
        wrist = wrist_kv(prefix, spans)
        # Same batched query block, sequence positions and attention mask as CraftPi0._query_kv.
        n = query.shape[0]
        query_tokens = jnp.broadcast_to(query, (tokens.shape[0], *query.shape)).astype(tokens.dtype)
        query_mask = jnp.concatenate([jnp.broadcast_to(mask[:, None], (mask.shape[0], n, mask.shape[1])),
                                      jnp.ones((mask.shape[0], n, n), bool)], axis=-1)
        query_pos = jnp.sum(mask, axis=1)[:, None]+jnp.arange(n)[None]
        _, kv = self.PaliGemma.llm([query_tokens, None], mask=query_mask, positions=query_pos, kv_cache=prefix)
        return (jax.tree.map(lambda leaf: leaf[:, :, -n:], kv), wrist), query_pos[:, -1]+1

    def _query_kv(self, obs, queries, *, text=True, return_hidden=False):
        if text:
            return super()._query_kv(obs, queries, text=True, return_hidden=return_hidden)
        if return_hidden:
            raise ValueError('Hidden-state diagnostics use state_prefix on the supplement')
        graph, params = nnx.split(self)
        def encode(parameters, observation, query):
            return nnx.merge(graph, parameters)._state_and_wrists(observation, query)
        return jax.checkpoint(encode)(params, obs, queries)

    def _velocity(self, obs, skill_kv, state_kv, x, time, next_pos):
        state, wrist = state_kv
        base = super()._velocity(obs, skill_kv, state, x, time, next_pos)
        kv = jax.tree.map(lambda *leaves: jnp.concatenate(leaves, axis=2), skill_kv, state, wrist)
        keys = jax.tree.leaves(kv)[0].shape[2]
        tokens, mask, ar, condition = self.embed_suffix(obs, x, time)
        attention = jnp.concatenate([jnp.ones((x.shape[0], tokens.shape[1], keys), bool),
                                     pi0.make_attn_mask(mask, ar)], axis=-1)
        # Existing KV are already RoPE-encoded. Extra visual keys do not move the action positions.
        positions = next_pos[:, None] + jnp.cumsum(mask, axis=-1)-1
        (_, output), _ = self.PaliGemma.llm([None, tokens], mask=attention, positions=positions,
                                            kv_cache=kv, adarms_cond=[None, condition])
        supplemented = self.action_out_proj(output[:, -self.action_horizon:])
        # Serving restores the original projections at bf16. Match their output
        # dtype so the legacy Euler update rounds identically at alpha zero.
        velocity = base + jnp.tanh(self.supp_alpha.value) * (supplemented-base)
        return velocity.astype(base.dtype)

    def compute_loss_and_metrics(self, rng, observation, actions, *, train=False):
        loss, metrics = super().compute_loss_and_metrics(rng, observation, actions, train=train)
        return loss, dict(metrics, tanh_supp_alpha=jnp.tanh(self.supp_alpha.value))
