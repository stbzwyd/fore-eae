"""CRAFT skill/state bottleneck. Scoped adapters; no legacy source edits.

The two prefixes are independently encoded. Only their query K/V tokens reach
the action expert. Counterfactual target actions live in the reference scene.
"""
from __future__ import annotations

import dataclasses
from pathlib import Path
from typing import Any

import flax.nnx as nnx
from flax import struct, traverse_util
import jax
import jax.numpy as jnp
import numpy as np

from openpi.models import model as base_model, pi0, pi0_config


@struct.dataclass
class CraftObservation(base_model.Observation):
    craft_valid: Any = None
    craft_state_tokenized_prompt: Any = None
    craft_state_tokenized_prompt_mask: Any = None
    craft_pos_images: Any = None
    craft_pos_image_masks: Any = None
    craft_pos_state: Any = None
    craft_pos_tokenized_prompt: Any = None
    craft_pos_tokenized_prompt_mask: Any = None
    craft_neg_tokenized_prompt: Any = None
    craft_neg_tokenized_prompt_mask: Any = None
    craft_neg_valid: Any = None
    craft_neg_kind: Any = None
    craft_cf_index: Any = None
    craft_ref_valid: Any = None
    craft_ref_match: Any = None
    craft_ref_images: Any = None
    craft_ref_image_masks: Any = None
    craft_ref_state: Any = None
    craft_ref_state_tokenized_prompt: Any = None
    craft_ref_state_tokenized_prompt_mask: Any = None
    craft_ref_actions: Any = None
    craft_ref_tmask: Any = None
    craft_pres_tokenized_prompt: Any = None
    craft_pres_tokenized_prompt_mask: Any = None
    craft_anchor_tmask: Any = None


BASE_FIELDS = tuple(f.name for f in dataclasses.fields(base_model.Observation))
CRAFT_FIELDS = tuple(f.name for f in dataclasses.fields(CraftObservation) if f.name.startswith('craft_'))
_ORIGINAL_FROM_DICT = base_model.Observation.from_dict


def craft_from_dict(data):
    # Copy image mapping: the native uint8 conversion mutates this dictionary.
    base = _ORIGINAL_FROM_DICT(dict(data, image=dict(data['image'])))
    if 'craft_state_tokenized_prompt' not in data:
        return base
    fields = {k: data.get(k) for k in CRAFT_FIELDS}
    for prefix in ('pos', 'ref'):
        key = 'craft_'+prefix+'_images'
        if fields[key] is not None:
            extra = _ORIGINAL_FROM_DICT(dict(data, image=dict(fields[key]),
                image_mask=fields['craft_'+prefix+'_image_masks'], state=fields['craft_'+prefix+'_state']))
            fields[key] = extra.images
    return CraftObservation(**{k: getattr(base, k) for k in BASE_FIELDS}, **fields)


def install_observation_adapter():
    """Only the new launcher/server calls this, inside its own process."""
    if not getattr(base_model.Observation.from_dict, '_craft_adapter', False):
        def convert(cls, data):
            return craft_from_dict(data)
        convert._craft_adapter = True
        base_model.Observation.from_dict = classmethod(convert)


def preprocess(obs, rng, train=False):
    native = base_model.Observation(**{k: getattr(obs, k) for k in BASE_FIELDS})
    native = base_model.preprocess_observation(rng, native, train=train)
    return obs.replace(images=native.images, image_masks=native.image_masks)


@dataclasses.dataclass(frozen=True)
class CraftPi0Config(pi0_config.Pi0Config):
    craft_skill_queries: int = 32
    craft_state_queries: int = 32
    craft_beta: float = .03
    craft_gamma: float = 1.
    craft_tau: float = .1
    craft_aux_samples: int = 16
    craft_fm_only: bool = False
    craft_heldout_pairs: tuple = ('release>close',)

    def __post_init__(self):
        super().__post_init__()
        if not self.pi05 or self.fs_offsets or self.ck_lora_rank or self.ck_pc_w:
            raise ValueError('CRAFT requires Pi05 without foresight, PCC or check-only LoRA')
        if min(self.craft_skill_queries, self.craft_state_queries, self.craft_aux_samples) < 1:
            raise ValueError('Positive query/sample counts required')

    def create(self, rng):
        return CraftPi0(self, rngs=nnx.Rngs(rng))

    def inputs_spec(self, *, batch_size=1):
        native, actions = super().inputs_spec(batch_size=batch_size)
        b, h, a, l = batch_size, self.action_horizon, self.action_dim, self.max_token_len
        s = lambda shape, dtype=jnp.float32: jax.ShapeDtypeStruct(shape, dtype)
        fields = dict(craft_valid=s((b,)), craft_neg_valid=s((b, 3)),
                      craft_neg_kind=s((b, 3), jnp.int32), craft_cf_index=s((b,), jnp.int32),
                      craft_ref_valid=s((b,)), craft_ref_match=s((b,), jnp.int32),
                      craft_ref_actions=s((b, h, a)), craft_ref_tmask=s((b, h)),
                      craft_anchor_tmask=s((b, h)))
        for prefix in ['state', 'pos', 'ref_state', 'pres']:
            fields['craft_'+prefix+'_tokenized_prompt'] = s((b, l), jnp.int32)
            fields['craft_'+prefix+'_tokenized_prompt_mask'] = s((b, l), jnp.bool_)
        fields['craft_neg_tokenized_prompt'] = s((b, 3, l), jnp.int32)
        fields['craft_neg_tokenized_prompt_mask'] = s((b, 3, l), jnp.bool_)
        for prefix in ['pos', 'ref']:
            fields['craft_'+prefix+'_images'] = native.images
            fields['craft_'+prefix+'_image_masks'] = native.image_masks
            fields['craft_'+prefix+'_state'] = native.state
        return CraftObservation(**{k: getattr(native, k) for k in BASE_FIELDS}, **fields), actions

    def load(self, params, *, remove_extra_params=False):
        if remove_extra_params:
            raise ValueError('CRAFT restore must not drop query weights')
        model = nnx.eval_shape(self.create, jax.random.key(0))
        graph, state = nnx.split(model)
        expected = traverse_util.flatten_dict(state.to_pure_dict(), sep='/')
        supplied = traverse_util.flatten_dict(params, sep='/')
        if set(expected) != set(supplied):
            raise ValueError('CRAFT checkpoint tree mismatch: '+str(set(expected)^set(supplied)))
        for k, v in supplied.items():
            if isinstance(v, jax.ShapeDtypeStruct) or v.shape != expected[k].shape:
                raise ValueError('Invalid checkpoint leaf '+k)
        state.replace_by_pure_dict(params)
        return nnx.merge(graph, state)


def masked_mse(pred, target, mask):
    error = jnp.mean(jnp.square(pred-target), axis=-1)
    return jnp.sum(error*mask, axis=-1)/jnp.maximum(jnp.sum(mask, axis=-1), 1)


class CraftPi0(pi0.Pi0):
    def __init__(self, config, *, rngs):
        super().__init__(config, rngs=rngs)
        self.craft_config = config
        width = self.PaliGemma.llm.module.configs[0].width
        # Base-init loader replaces these with pretrained mean + seeded noise.
        self.craft_skill = nnx.Param(.02*jax.random.normal(rngs.params(), (config.craft_skill_queries, width)))
        self.craft_state = nnx.Param(.02*jax.random.normal(rngs.params(), (config.craft_state_queries, width)))

    def _query_kv(self, obs, queries, *, text=True, return_hidden=False):
        if not text:
            if obs.craft_state_tokenized_prompt is None:
                raise ValueError('CRAFT state-only tokenized prompt is mandatory')
            obs = obs.replace(tokenized_prompt=obs.craft_state_tokenized_prompt,
                              tokenized_prompt_mask=obs.craft_state_tokenized_prompt_mask)
        tokens, mask, ar = self.embed_prefix(obs)
        n = queries.shape[0]
        positions = jnp.cumsum(mask, axis=1)-1
        (prefix_hidden, _), prefix_kv = self.PaliGemma.llm(
            [tokens, None], mask=pi0.make_attn_mask(mask, ar), positions=positions)
        # Evaluate the block-triangular mask using a prefix cache. This preserves
        # even padded prefix outputs exactly: native all-masked softmax rows
        # otherwise depend on the total sequence length. Queries still attend
        # all valid prefix tokens and each other, with gradients through cache.
        query_tokens = jnp.broadcast_to(queries, (tokens.shape[0], *queries.shape)).astype(tokens.dtype)
        query_mask = jnp.concatenate([jnp.broadcast_to(mask[:, None], (mask.shape[0], n, mask.shape[1])),
                                      jnp.ones((mask.shape[0], n, n), bool)], axis=-1)
        query_pos = jnp.sum(mask, axis=1)[:, None]+jnp.arange(n)[None]
        (query_hidden, _), kv = self.PaliGemma.llm([query_tokens, None], mask=query_mask,
                                                 positions=query_pos, kv_cache=prefix_kv)
        result = (jax.tree.map(lambda x: x[:, :, -n:], kv), query_pos[:, -1]+1)
        return (*result, jnp.concatenate([prefix_hidden, query_hidden], axis=1)) if return_hidden else result

    def _velocity(self, obs, skill_kv, state_kv, x, time, next_pos):
        kv = jax.tree.map(lambda a, b: jnp.concatenate([a, b], axis=2), skill_kv, state_kv)
        tokens, mask, ar, condition = self.embed_suffix(obs, x, time)
        q = self.craft_config.craft_skill_queries + self.craft_config.craft_state_queries
        attention = jnp.concatenate([jnp.ones((x.shape[0], tokens.shape[1], q), bool),
                                     pi0.make_attn_mask(mask, ar)], axis=-1)
        positions = next_pos[:, None]+jnp.cumsum(mask, axis=-1)-1
        (_, output), _ = self.PaliGemma.llm([None, tokens], mask=attention, positions=positions,
                                          kv_cache=kv, adarms_cond=[None, condition])
        return self.action_out_proj(output[:, -self.action_horizon:])

    def _prepare(self, obs, rng=None, train=False):
        obs = preprocess(obs, rng, train)
        skill, pos = self._query_kv(obs, self.craft_skill.value)
        state, _ = self._query_kv(obs, self.craft_state.value, text=False)
        return obs, skill, state, pos

    def _auxiliary(self, rng, obs, actions, state_kv, x, t, u, *, train=False):
        cfg = self.craft_config
        k = min(cfg.craft_aux_samples, actions.shape[0])
        idx = jnp.argsort(-obs.craft_valid, stable=True)[:k]
        a = jax.tree.map(lambda z: z[idx], obs)
        action, x, t, u = actions[idx], x[idx], t[idx], u[idx]
        sg = jax.lax.stop_gradient
        state = jax.tree.map(lambda z: sg(z[:, idx]), state_kv)
        prng, rrng, nrng, trng = jax.random.split(rng, 4)
        p = a.replace(images=a.craft_pos_images, image_masks=a.craft_pos_image_masks,
                      state=a.craft_pos_state, tokenized_prompt=a.craft_pos_tokenized_prompt,
                      tokenized_prompt_mask=a.craft_pos_tokenized_prompt_mask)
        p = preprocess(p, prng, train)
        candidates = [self._query_kv(p, self.craft_skill.value)]
        for n in range(3):
            negative = a.replace(tokenized_prompt=a.craft_neg_tokenized_prompt[:, n],
                                 tokenized_prompt_mask=a.craft_neg_tokenized_prompt_mask[:, n])
            candidates.append(self._query_kv(negative, self.craft_skill.value))
        sigma = 1+jnp.mean(jnp.square(action), axis=(-1, -2))
        scores = jnp.stack([-jnp.mean(jnp.square(self._velocity(a, c, state, x, t, pos)-u),
                                     axis=(-1, -2))/sigma for c, pos in candidates], axis=1)
        valid = jnp.concatenate([jnp.ones((k, 1), bool), a.craft_neg_valid.astype(bool)], axis=1)
        logits = jnp.where(valid, scores/cfg.craft_tau, -jnp.inf)
        skill_loss = -jax.nn.log_softmax(logits, axis=1)[:, 0]
        skill_valid = a.craft_valid*(jnp.sum(a.craft_neg_valid, axis=1) > 0)
        skill_loss *= skill_valid

        graph, params = nnx.split(self)
        frozen = nnx.merge(graph, jax.tree.map(sg, params))
        r = a.replace(images=a.craft_ref_images, image_masks=a.craft_ref_image_masks,
                      state=a.craft_ref_state,
                      craft_state_tokenized_prompt=a.craft_ref_state_tokenized_prompt,
                      craft_state_tokenized_prompt_mask=a.craft_ref_state_tokenized_prompt_mask)
        r = preprocess(r, rrng, train)
        reference_state, _ = self._query_kv(r, self.craft_state.value, text=False)
        reference_state = jax.tree.map(sg, reference_state)
        # Candidate dimension follows layer and batch dimensions in every KV leaf.
        neg_kv = jax.tree.map(lambda *zs: jnp.stack(zs, axis=2), *[v[0] for v in candidates[1:]])
        cf = jnp.clip(a.craft_cf_index, 0, 2)
        chosen = jax.tree.map(lambda z: jax.vmap(lambda v, i: v[:, i], in_axes=(1, 0), out_axes=1)(z, cf), neg_kv)
        neg_positions = jnp.stack([v[1] for v in candidates[1:]], axis=1)
        pos = jnp.take_along_axis(neg_positions, cf[:, None], axis=1)[:, 0]
        nr = jax.random.normal(nrng, a.craft_ref_actions.shape)
        tr = jax.random.beta(trng, 1.5, 1, (k,))*.999+.001
        xr = tr[:, None, None]*nr+(1-tr[:, None, None])*a.craft_ref_actions
        ur = nr-a.craft_ref_actions
        vc = frozen._velocity(r, chosen, reference_state, xr, tr, pos)
        change = masked_mse(vc, ur, a.craft_ref_tmask)*a.craft_ref_valid*a.craft_valid
        pres = a.replace(tokenized_prompt=a.craft_pres_tokenized_prompt,
                         tokenized_prompt_mask=a.craft_pres_tokenized_prompt_mask)
        pres_kv, pres_pos = self._query_kv(pres, self.craft_skill.value)
        vp = frozen._velocity(a, pres_kv, state, x, t, pres_pos)
        preserve = masked_mse(vp, u, a.craft_anchor_tmask)*a.craft_valid
        aux = cfg.craft_beta*skill_loss + cfg.craft_gamma*(change+preserve)
        scattered = jnp.zeros((actions.shape[0],)).at[idx].set(aux)*(actions.shape[0]/k)
        metrics = dict(craft_skill=jnp.mean(skill_loss), craft_change=jnp.mean(change), craft_pres=jnp.mean(preserve),
                       craft_valid=jnp.mean(obs.craft_valid), craft_aux_valid=jnp.mean(a.craft_valid),
                       craft_skill_acc=jnp.sum((jnp.argmax(logits, axis=1)==0)*skill_valid)/jnp.maximum(jnp.sum(skill_valid), 1),
                       craft_ref_exact=jnp.mean(a.craft_ref_match==1), craft_ref_arm_verb=jnp.mean(a.craft_ref_match==2))
        for n, kind in enumerate(['motion', 'arm', 'object']):
            metrics['craft_neg_'+kind] = jnp.mean(a.craft_neg_valid[:, n]*a.craft_valid)
        return scattered, metrics

    def compute_loss_and_metrics(self, rng, observation, actions, *, train=False):
        prng, nrng, trng, arng = jax.random.split(rng, 4)
        obs, skill, state, pos = self._prepare(observation, prng, train)
        noise = jax.random.normal(nrng, actions.shape)
        t = jax.random.beta(trng, 1.5, 1, actions.shape[:-2])*.999+.001
        x = t[:, None, None]*noise+(1-t[:, None, None])*actions
        u = noise-actions
        v = self._velocity(obs, skill, state, x, t, pos)
        loss = jnp.mean(jnp.square(v-u), axis=-1)
        metrics = dict(fm_loss=jnp.mean(loss))
        if not self.craft_config.craft_fm_only and obs.craft_valid is not None:
            aux, additional = self._auxiliary(arng, obs, actions, state, x, t, u, train=train)
            loss += aux[:, None]
            metrics.update(additional)
        return loss, metrics

    def compute_loss(self, rng, observation, actions, *, train=False):
        return self.compute_loss_and_metrics(rng, observation, actions, train=train)[0]

    def sample_actions(self, rng, observation, *, num_steps=10, noise=None):
        obs, skill, state, pos = self._prepare(observation)
        if noise is None:
            noise = jax.random.normal(rng, (obs.state.shape[0], self.action_horizon, self.action_dim))
        dt = -1./num_steps
        def step(carry):
            x, t = carry
            return x+dt*self._velocity(obs, skill, state, x, jnp.full((x.shape[0],), t), pos), t+dt
        return jax.lax.while_loop(lambda c: c[1] >= -dt/2, step, (noise, 1.))[0]

    def sample_and_check(self, observation, noise, *, num_steps=10):
        # E0's first-candidate API must use the bottleneck as well. CRAFT does
        # not train check logits; the server rejects score-based selection.
        b, n = noise.shape[:2]
        obs = jax.tree.map(lambda z: jnp.repeat(z, n, axis=0), observation)
        actions = self.sample_actions(jax.random.key(0), obs, num_steps=num_steps,
                                      noise=noise.reshape(b*n, *noise.shape[2:]))
        return actions.reshape(noise.shape), jnp.zeros((b, n, 3), jnp.float32)

    def check_chunks(self, *args, **kwargs):
        raise NotImplementedError('CRAFT has no trained check head; use first-candidate evaluation')


@dataclasses.dataclass(frozen=True)
class CraftWeightLoader:
    params_path: str
    base_init: bool
    seed: int = 42
    query_mean_path: str = ''

    def load(self, reference):
        from openpi.training.weight_loaders import _merge_params
        loaded = base_model.restore_params(self.params_path, restore_type=np.ndarray)
        flat = traverse_util.flatten_dict(loaded, sep='/')
        expected = traverse_util.flatten_dict(reference, sep='/')
        if self.base_init:
            if any(k.startswith('craft_') for k in flat):
                raise ValueError('base_init must load B0, not trained CRAFT')
            key = next(k for k in flat if k.endswith('embedder/input_embedding'))
            table = flat[key]
            mean = np.zeros(table.shape[1], np.float64)
            for start in range(0, len(table), 4096):
                mean += table[start:start+4096].astype(np.float64).sum(axis=0)
            mean = (mean/len(table)).astype(np.float32)
            if self.query_mean_path:
                p = Path(self.query_mean_path)
                if p.exists():
                    if not np.array_equal(np.load(p), mean): raise ValueError('Frozen B0 embedding mean differs')
                else:
                    p.parent.mkdir(parents=True, exist_ok=True)
                    with p.open('xb') as f: np.save(f, mean)
            rng = np.random.default_rng(self.seed)
            for key in ['craft_skill', 'craft_state']:
                shape = expected[key].shape
                flat[key] = mean[None, :]+rng.normal(0, .02, shape).astype(np.float32)
            loaded = traverse_util.unflatten_dict(flat, sep='/')
        else:
            if set(flat) != set(expected): raise ValueError('Trained CRAFT tree must match exactly')
        return _merge_params(loaded, reference, missing_regex='.*lora.*|fs_.*|ck_.*')


def add_craft_to_train_config(config, *, base_init, **overrides):
    from craft_data_20261031 import CraftDataFactory
    fields = dataclasses.asdict(config.model)
    fields.update(overrides)
    model = CraftPi0Config(**fields)
    mean_path = Path(__file__).parents[1]/'craft_20261031/query_init_mean.npy'
    loader = CraftWeightLoader(config.weight_loader.params_path, base_init, config.seed, str(mean_path))
    data = config.data if isinstance(config.data, CraftDataFactory) else CraftDataFactory(config.data)
    return dataclasses.replace(config, model=model, weight_loader=loader, data=data)
