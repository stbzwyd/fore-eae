"""Pure-command query input, retaining the original no-command state branch.

Only this new variant uses the adapter. There is no additional parameter or
loss: craft_skill/craft_state remain the original 32+32 learned query leaves.
Instruction content is selected BEFORE a fresh language-model forward, never
from a multimodal contextual cache. Numeric proprioception cannot enter that
forward. State KV and the action suffix retain the old position schedule;
instruction positions necessarily refer to its compact command-only sequence.
"""
from __future__ import annotations

import dataclasses
from pathlib import Path
import sys
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT/'training/scaleup_20261104'))
from scale_model import ScaleModelConfig
from craft_objective_model_20261101 import CraftObjectiveFixPi0
from craft_model_20261031 import CraftObservation, preprocess
import craft_model_20261031 as craft
from language_condition_bridge import tokenize_with_instruction_span
import flax.nnx as nnx
from flax import struct
import jax
import jax.numpy as jnp
import numpy as np
from openpi import transforms as tr
from openpi.models import model as base_model, pi0


@struct.dataclass
class TextQueryObservation(CraftObservation):
    textquery_instruction_mask: Any = None


def install_observation_adapter():
    craft.install_observation_adapter()
    if getattr(base_model.Observation.from_dict, '_textquery_adapter', False):
        return
    original = base_model.Observation.from_dict

    def convert(cls, data):
        obs = original(data)
        if 'textquery_instruction_mask' not in data:
            return obs
        return TextQueryObservation(**{f.name: getattr(obs, f.name) for f in dataclasses.fields(obs)},
            textquery_instruction_mask=data['textquery_instruction_mask'])

    convert._textquery_adapter = True
    # The inherited launcher may install the existing CRAFT adapter again.
    convert._craft_adapter = True
    base_model.Observation.from_dict = classmethod(convert)


@dataclasses.dataclass(frozen=True)
class InstructionContent:
    tokenizer: object

    def __call__(self, data):
        prompt = data['prompt']
        if not isinstance(prompt, str):
            prompt = prompt.item()
        if not self.tokenizer.discrete_state_input:
            raise ValueError('This variant uses the existing pi0.5 prompt layout')
        encoded = tokenize_with_instruction_span(self.tokenizer.tokenizer, prompt, np.asarray(data['state']))
        return dict(data, textquery_instruction_mask=encoded.language_span_mask)


@dataclasses.dataclass(frozen=True)
class TextQueryDataFactory:
    base: object

    def create(self, assets_dirs, model_config):
        data = self.base.create(assets_dirs, model_config)
        inputs = []
        for transform in data.model_transforms.inputs:
            if isinstance(transform, tr.TokenizePrompt):
                inputs.append(InstructionContent(transform))
            inputs.append(transform)
        if not any(isinstance(t, InstructionContent) for t in inputs):
            raise ValueError('Existing TokenizePrompt transform is required')
        return dataclasses.replace(data, model_transforms=dataclasses.replace(data.model_transforms, inputs=inputs))


@dataclasses.dataclass(frozen=True)
class TextQueryConfig(ScaleModelConfig):
    def __post_init__(self):
        super().__post_init__()
        if self.scale_interface != 'bottleneck' or not self.craft_fm_only:
            raise ValueError('Text-query experiment retains the FM-only bottleneck')
        if (self.craft_skill_queries, self.craft_state_queries) != (32, 32):
            raise ValueError('The minimum experiment retains 32+32 queries')

    def create(self, rng):
        return TextQueryPi0(self, rngs=nnx.Rngs(rng))

    def inputs_spec(self, *, batch_size=1):
        obs, actions = super().inputs_spec(batch_size=batch_size)
        return TextQueryObservation(**{f.name: getattr(obs, f.name) for f in dataclasses.fields(obs)},
            textquery_instruction_mask=jax.ShapeDtypeStruct((batch_size, self.max_token_len), jnp.bool_)), actions


class TextQueryPi0(CraftObjectiveFixPi0):
    def _instruction_query_kv(self, ids, mask):
        graph, params = nnx.split(self)

        def encode(parameters, token_ids, content_mask):
            model = nnx.merge(graph, parameters)
            return model._instruction_query_kv_unremat(token_ids, content_mask)

        return jax.checkpoint(encode)(params, ids, mask)

    def _instruction_query_kv_unremat(self, ids, mask):
        # No observation, image embedding, state or multimodal cache is passed
        # to this function. Replacing masked IDs also removes their values from
        # the unused padding rows; only source-offset-identified command tokens
        # are readable at any transformer layer.
        mask = jnp.asarray(mask, jnp.bool_)
        ids = jnp.where(mask, ids, 0)
        tokens = self.PaliGemma.llm(ids, method='embed')
        ar = jnp.zeros(mask.shape[-1], jnp.bool_)
        positions = jnp.cumsum(mask, axis=1)-1
        _, cache = self.PaliGemma.llm([tokens, None],
            mask=pi0.make_attn_mask(mask, ar), positions=positions)
        queries = self.craft_skill.value
        n = queries.shape[0]
        qtokens = jnp.broadcast_to(queries, (tokens.shape[0], *queries.shape)).astype(tokens.dtype)
        qmask = jnp.concatenate([jnp.broadcast_to(mask[:, None], (mask.shape[0], n, mask.shape[1])),
                                jnp.ones((mask.shape[0], n, n), jnp.bool_)], axis=-1)
        qpos = jnp.sum(mask, axis=1)[:, None]+jnp.arange(n)[None]
        _, cache = self.PaliGemma.llm([qtokens, None], mask=qmask, positions=qpos, kv_cache=cache)
        return jax.tree.map(lambda value: value[:, :, -n:], cache)

    def _prepare(self, obs, rng=None, train=False):
        obs = preprocess(obs, rng, train)
        if obs.textquery_instruction_mask is None:
            raise ValueError('Fresh instruction-content mask is required in training and serving')
        mask = obs.textquery_instruction_mask & obs.tokenized_prompt_mask
        instruction = self._instruction_query_kv(obs.tokenized_prompt, mask)
        # Exactly the inherited state branch, including image/state tokens,
        # query weights and RoPE positions; it never receives command content.
        state, state_end = self._query_kv(obs, self.craft_state.value, text=False)
        # Old skill end = valid_images + full_prompt_length + n_skill.
        # Recover it from the already encoded state branch without another
        # image/full-prompt forward. Thus action positions remain unchanged.
        next_pos = (state_end-jnp.sum(obs.craft_state_tokenized_prompt_mask, axis=1)
                    +jnp.sum(obs.tokenized_prompt_mask, axis=1)
                    +self.craft_config.craft_skill_queries-self.craft_config.craft_state_queries)
        return obs, instruction, state, next_pos
