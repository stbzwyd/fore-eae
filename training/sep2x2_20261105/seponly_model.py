"""S: separate visual/state and instruction KV, with no query compression.

The first encoding never receives instruction text. The second encodes the
unchanged complete prefix, but only tokenizer-identified instruction content
can reach the action expert. Both branches retain their original RoPE keys.
No new trainable parameter is introduced; B0's parameter tree loads directly.
"""
from __future__ import annotations

import dataclasses
from pathlib import Path
import sys
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT/'training/craft_20261101_objective_fix'))
from craft_objective_model_20261101 import CraftObjectiveFixConfig
from craft_model_20261031 import CraftObservation, preprocess
from language_condition_bridge import tokenize_with_instruction_span

import flax.nnx as nnx
from flax import struct
import jax
import jax.numpy as jnp
import numpy as np
from openpi import transforms as tr
from openpi.models import model as base_model, pi0


@struct.dataclass
class SeparationObservation(CraftObservation):
    sep_instruction_mask: Any = None


def install_observation_adapter():
    """Install after the native CRAFT adapter, in the new process only."""
    if getattr(base_model.Observation.from_dict, '_separation_adapter', False):
        return
    original = base_model.Observation.from_dict

    def convert(cls, data):
        obs = original(data)
        if 'sep_instruction_mask' not in data:
            return obs
        return SeparationObservation(
            **{f.name: getattr(obs, f.name) for f in dataclasses.fields(obs)},
            sep_instruction_mask=data['sep_instruction_mask'])

    convert._separation_adapter = True
    base_model.Observation.from_dict = classmethod(convert)


@dataclasses.dataclass(frozen=True)
class InstructionBoundary:
    tokenizer: object

    def __call__(self, data):
        prompt = data['prompt']
        if not isinstance(prompt, str):
            prompt = prompt.item()
        if not self.tokenizer.discrete_state_input:
            raise ValueError('S requires Pi0.5 discrete state tokenization')
        encoded = tokenize_with_instruction_span(
            self.tokenizer.tokenizer, prompt, np.asarray(data['state']))
        # Keep the original TokenizePrompt in the transform sequence. This
        # annotation reads exactly its string/state without changing either.
        return dict(data, sep_instruction_mask=encoded.language_span_mask)


@dataclasses.dataclass(frozen=True)
class SeparationDataFactory:
    base: object

    def create(self, assets_dirs, model_config):
        data = self.base.create(assets_dirs, model_config)
        inputs = []
        for transform in data.model_transforms.inputs:
            if isinstance(transform, tr.TokenizePrompt):
                inputs.append(InstructionBoundary(transform))
            inputs.append(transform)
        if not any(isinstance(t, InstructionBoundary) for t in inputs):
            raise ValueError('Missing original TokenizePrompt transform')
        return dataclasses.replace(data, model_transforms=dataclasses.replace(
            data.model_transforms, inputs=inputs))


@dataclasses.dataclass(frozen=True)
class SeparationOnlyConfig(CraftObjectiveFixConfig):
    def __post_init__(self):
        super().__post_init__()
        if not self.craft_fm_only:
            raise ValueError('The separation-only comparison uses FM only')

    def create(self, rng):
        return SeparationOnlyPi0(self, rngs=nnx.Rngs(rng))

    def inputs_spec(self, *, batch_size=1):
        obs, actions = super().inputs_spec(batch_size=batch_size)
        fields = {f.name: getattr(obs, f.name) for f in dataclasses.fields(obs)}
        return SeparationObservation(**fields, sep_instruction_mask=jax.ShapeDtypeStruct(
            (batch_size, self.max_token_len), jnp.bool_)), actions


class SeparationOnlyPi0(pi0.Pi0):
    # Inherit Pi0.__init__ unchanged: not even a dormant query parameter.
    def _encode_prefix(self, obs):
        # Match bn42's whole-prefix rematerialization so retaining two full
        # encoder graphs does not create an avoidable activation-memory spike.
        graph, params = nnx.split(self)

        def encode(parameters, observation):
            model = nnx.merge(graph, parameters)
            return model._encode_prefix_unremat(observation)

        return jax.checkpoint(encode)(params, obs)

    def _encode_prefix_unremat(self, obs):
        tokens, mask, ar = self.embed_prefix(obs)
        _, cache = self.PaliGemma.llm(
            [tokens, None], mask=pi0.make_attn_mask(mask, ar),
            positions=jnp.cumsum(mask, axis=1)-1)
        return cache, mask, jnp.sum(mask, axis=1)

    def _separated_branches(self, obs):
        if obs.craft_state_tokenized_prompt is None or obs.sep_instruction_mask is None:
            raise ValueError('S needs both state-only tokens and tokenizer instruction boundaries')
        state_obs = obs.replace(tokenized_prompt=obs.craft_state_tokenized_prompt,
            tokenized_prompt_mask=obs.craft_state_tokenized_prompt_mask)
        state_kv, state_mask, state_end = self._encode_prefix(state_obs)
        full_kv, full_mask, full_end = self._encode_prefix(obs)
        ntext = obs.tokenized_prompt.shape[1]
        instruction_mask = jnp.asarray(obs.sep_instruction_mask, bool)
        if instruction_mask.shape != obs.tokenized_prompt_mask.shape:
            raise ValueError('Instruction boundary shape differs from original text token array')
        instruction_mask &= full_mask[:, -ntext:]
        # Static padding avoids data-dependent shapes under JIT. Noninstruction
        # KV slots are zero AND masked; the action expert cannot read them.
        # S retains every actual instruction token, without learned pooling.
        instruction_kv = jax.tree.map(lambda x: jnp.where(
            instruction_mask[None, :, :, None, None], x[:, :, -ntext:], 0), full_kv)
        return state_kv, instruction_kv, state_mask, instruction_mask, jnp.maximum(state_end, full_end)

    def _prepare(self, obs, rng=None, train=False):
        obs = preprocess(obs, rng, train)
        state, instruction, smask, imask, next_pos = self._separated_branches(obs)
        cache = jax.tree.map(lambda a, b: jnp.concatenate([a, b], axis=2), state, instruction)
        return obs, cache, jnp.concatenate([smask, imask], axis=1), next_pos

    def _velocity(self, obs, cache, prefix_mask, x, time, next_pos):
        tokens, mask, ar, condition = self.embed_suffix(obs, x, time)
        attention = jnp.concatenate([
            jnp.broadcast_to(prefix_mask[:, None], (x.shape[0], tokens.shape[1], prefix_mask.shape[1]))
                & mask[:, :, None],
            pi0.make_attn_mask(mask, ar)], axis=-1)
        positions = next_pos[:, None]+jnp.cumsum(mask, axis=-1)-1
        (_, output), _ = self.PaliGemma.llm([None, tokens], mask=attention,
            positions=positions, kv_cache=cache, adarms_cond=[None, condition])
        return self.action_out_proj(output[:, -self.action_horizon:])

    def compute_loss_and_metrics(self, rng, observation, actions, *, train=False):
        # Exact FM random-key/noise/time/reduction recipe used by P/C/bn42.
        prng, nrng, trng, _ = jax.random.split(rng, 4)
        obs, cache, mask, pos = self._prepare(observation, prng, train)
        noise = jax.random.normal(nrng, actions.shape)
        time = jax.random.beta(trng, 1.5, 1, actions.shape[:-2])*.999+.001
        x = time[:, None, None]*noise+(1-time[:, None, None])*actions
        velocity = self._velocity(obs, cache, mask, x, time, pos)
        loss = jnp.mean(jnp.square(velocity-(noise-actions)), axis=-1)
        return loss, {'fm_loss': jnp.mean(loss)}

    def compute_loss(self, rng, observation, actions, *, train=False):
        return self.compute_loss_and_metrics(rng, observation, actions, train=train)[0]

    def sample_actions(self, rng, observation, *, num_steps=10, noise=None):
        obs, cache, mask, pos = self._prepare(observation)
        if noise is None:
            noise = jax.random.normal(rng, (obs.state.shape[0], self.action_horizon, self.action_dim))
        dt = -1./num_steps

        def step(carry):
            x, time = carry
            velocity = self._velocity(obs, cache, mask, x, jnp.full((x.shape[0],), time), pos)
            return x+dt*velocity, time+dt

        return jax.lax.while_loop(lambda c: c[1] >= -dt/2, step, (noise, 1.))[0]

    def sample_and_check(self, observation, noise, *, num_steps=10):
        b, n = noise.shape[:2]
        obs = jax.tree.map(lambda x: jnp.repeat(x, n, axis=0), observation)
        actions = self.sample_actions(jax.random.key(0), obs, num_steps=num_steps,
            noise=noise.reshape(b*n, *noise.shape[2:]))
        return actions.reshape(noise.shape), jnp.zeros((b, n, 3), jnp.float32)

    def check_chunks(self, *args, **kwargs):
        raise NotImplementedError('S trains no checker; use first-candidate evaluation')
