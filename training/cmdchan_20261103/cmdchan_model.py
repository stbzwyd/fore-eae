"""Command channel on a frozen pi05 policy. Scoped adapters; no legacy source edits.

A small zero-init transformer reads stop-gradient base states (the action expert's final
action tokens and the VLM prefix's final hidden states, i.e. image + command) and adds a
velocity correction delta to the frozen base velocity. Freezing keeps the base weights, not
the behaviour: delta changes the actions, so the preserve loss penalises delta itself.
"""
from __future__ import annotations

import dataclasses
from typing import Any

import einops
import flax.nnx as nnx
from flax import struct
import jax
import jax.numpy as jnp
import numpy as np

from openpi.models import model as base_model, pi0, pi0_config
from openpi.shared import nnx_utils
from openpi.training import config as upstream_config


@struct.dataclass
class CmdChanObservation(base_model.Observation):
    # 1 = branch-window frame (fit its own target), 0 = preserve frame (delta -> 0)
    cmdchan_w: Any = None


BASE_FIELDS = tuple(f.name for f in dataclasses.fields(base_model.Observation))
_ORIGINAL_FROM_DICT = base_model.Observation.from_dict


def cmdchan_from_dict(data):
    base = _ORIGINAL_FROM_DICT(dict(data, image=dict(data['image'])))
    if 'cmdchan_w' not in data:
        return base
    return CmdChanObservation(**{k: getattr(base, k) for k in BASE_FIELDS}, cmdchan_w=data['cmdchan_w'])


def install_observation_adapter():
    """Only the new launcher/server calls this, inside its own process."""
    if not getattr(base_model.Observation.from_dict, '_cmdchan_adapter', False):
        def convert(cls, data):
            return cmdchan_from_dict(data)
        convert._cmdchan_adapter = True
        base_model.Observation.from_dict = classmethod(convert)


def native(obs):
    return base_model.Observation(**{k: getattr(obs, k) for k in BASE_FIELDS})


@dataclasses.dataclass(frozen=True)
class CmdChanPi0Config(pi0_config.Pi0Config):
    cc_width: int = 512
    cc_depth: int = 2
    cc_heads: int = 8
    cc_preserve_w: float = 1.

    def __post_init__(self):
        super().__post_init__()
        if not self.pi05 or self.fs_offsets or self.ck_lora_rank or self.ck_pc_w:
            raise ValueError('cmdchan requires Pi05 without foresight, PCC or check-only LoRA')
        if self.cc_width % self.cc_heads or self.cc_depth < 1:
            raise ValueError('Invalid channel shape')

    def create(self, rng):
        return CmdChanPi0(self, rngs=nnx.Rngs(rng))

    def inputs_spec(self, *, batch_size=1):
        observation, actions = super().inputs_spec(batch_size=batch_size)
        w = jax.ShapeDtypeStruct((batch_size,), jnp.float32)
        return CmdChanObservation(**{k: getattr(observation, k) for k in BASE_FIELDS}, cmdchan_w=w), actions


class _Attention(nnx.Module):
    def __init__(self, width, heads, *, rngs):
        self.heads = heads
        self.q = nnx.Linear(width, width, rngs=rngs)
        self.k = nnx.Linear(width, width, rngs=rngs)
        self.v = nnx.Linear(width, width, rngs=rngs)
        self.o = nnx.Linear(width, width, rngs=rngs)

    def __call__(self, x, context, mask=None):
        split = lambda z: einops.rearrange(z, 'b s (h d) -> b h s d', h=self.heads)
        q, k, v = split(self.q(x)), split(self.k(context)), split(self.v(context))
        logits = jnp.einsum('bhqd,bhkd->bhqk', q, k)/np.sqrt(q.shape[-1])
        if mask is not None:
            logits = jnp.where(mask[:, None, None, :], logits, -1e9)
        out = jnp.einsum('bhqk,bhkd->bhqd', jax.nn.softmax(logits, axis=-1), v)
        return self.o(einops.rearrange(out, 'b h s d -> b s (h d)'))


class _Block(nnx.Module):
    def __init__(self, width, heads, *, rngs):
        self.norm_self = nnx.LayerNorm(width, rngs=rngs)
        self.self_attn = _Attention(width, heads, rngs=rngs)
        self.norm_cross = nnx.LayerNorm(width, rngs=rngs)
        self.cross_attn = _Attention(width, heads, rngs=rngs)
        self.norm_mlp = nnx.LayerNorm(width, rngs=rngs)
        self.mlp_in = nnx.Linear(width, 4*width, rngs=rngs)
        self.mlp_out = nnx.Linear(4*width, width, rngs=rngs)

    def __call__(self, h, context, mask):
        y = self.norm_self(h)
        h = h+self.self_attn(y, y)
        h = h+self.cross_attn(self.norm_cross(h), context, mask)
        return h+self.mlp_out(nnx.gelu(self.mlp_in(self.norm_mlp(h))))


class CommandChannel(nnx.Module):
    def __init__(self, action_width, prefix_width, out_dim, horizon, width, depth, heads, *, rngs):
        self.depth = depth
        self.action_norm = nnx.LayerNorm(action_width, rngs=rngs)
        self.action_in = nnx.Linear(action_width, width, rngs=rngs)
        self.prefix_norm = nnx.LayerNorm(prefix_width, rngs=rngs)
        self.prefix_in = nnx.Linear(prefix_width, width, rngs=rngs)
        self.position = nnx.Param(.02*jax.random.normal(rngs.params(), (horizon, width)))
        for i in range(depth):
            setattr(self, f'block_{i}', _Block(width, heads, rngs=rngs))
        self.out_norm = nnx.LayerNorm(width, rngs=rngs)
        # Zero init: delta == 0 exactly, so the untrained model is the base policy bit for bit.
        self.out = nnx.Linear(width, out_dim, kernel_init=nnx.initializers.zeros,
                              bias_init=nnx.initializers.zeros, rngs=rngs)

    def __call__(self, action_hidden, prefix_hidden, prefix_mask):
        h = self.action_in(self.action_norm(action_hidden.astype(jnp.float32)))+self.position.value
        context = self.prefix_in(self.prefix_norm(prefix_hidden.astype(jnp.float32)))
        for i in range(self.depth):
            h = getattr(self, f'block_{i}')(h, context, prefix_mask)
        return self.out(self.out_norm(h))


def _masked_mean(x, w):
    return jnp.sum(x*w)/jnp.maximum(jnp.sum(w), 1.)


class CmdChanPi0(pi0.Pi0):
    def __init__(self, config, *, rngs):
        super().__init__(config, rngs=rngs)
        self.cc_preserve_w = config.cc_preserve_w
        prefix_cfg, action_cfg = self.PaliGemma.llm.module.configs
        self.cmdchan = CommandChannel(action_cfg.width, prefix_cfg.width, config.action_dim, config.action_horizon,
                                      config.cc_width, config.cc_depth, config.cc_heads, rngs=rngs)

    def _delta(self, action_hidden, prefix_hidden, prefix_mask):
        sg = jax.lax.stop_gradient
        return self.cmdchan(sg(action_hidden), sg(prefix_hidden), prefix_mask)

    def compute_loss_and_metrics(self, rng, observation, actions, *, train=False):
        preprocess_rng, noise_rng, time_rng = jax.random.split(rng, 3)
        w = getattr(observation, 'cmdchan_w', None)
        obs = base_model.preprocess_observation(preprocess_rng, native(observation), train=train)
        batch_shape = actions.shape[:-2]
        w = jnp.ones(batch_shape, jnp.float32) if w is None else w.astype(jnp.float32)
        noise = jax.random.normal(noise_rng, actions.shape)
        time = jax.random.beta(time_rng, 1.5, 1, batch_shape)*.999+.001
        x_t = time[..., None, None]*noise+(1-time[..., None, None])*actions
        u_t = noise-actions
        prefix_tokens, prefix_mask, prefix_ar_mask = self.embed_prefix(obs)
        suffix_tokens, suffix_mask, suffix_ar_mask, adarms_cond = self.embed_suffix(obs, x_t, time)
        input_mask = jnp.concatenate([prefix_mask, suffix_mask], axis=1)
        ar_mask = jnp.concatenate([prefix_ar_mask, suffix_ar_mask], axis=0)
        (prefix_out, suffix_out), _ = self.PaliGemma.llm(
            [prefix_tokens, suffix_tokens], mask=pi0.make_attn_mask(input_mask, ar_mask),
            positions=jnp.cumsum(input_mask, axis=1)-1, adarms_cond=[None, adarms_cond])
        hidden = suffix_out[:, -self.action_horizon:]
        v_base = jax.lax.stop_gradient(self.action_out_proj(hidden))
        delta = self._delta(hidden, prefix_out, prefix_mask)
        fit = jnp.mean(jnp.square(v_base+delta-u_t), axis=-1)
        size = jnp.mean(jnp.square(delta), axis=-1)
        loss = w[:, None]*fit+(1-w)[:, None]*self.cc_preserve_w*size
        branch, keep = w[:, None]*jnp.ones_like(fit), (1-w)[:, None]*jnp.ones_like(fit)
        metrics = dict(cc_fit=_masked_mean(fit, branch),
                       cc_base_fit=_masked_mean(jnp.mean(jnp.square(v_base-u_t), axis=-1), branch),
                       cc_branch_delta2=_masked_mean(size, branch), cc_pres_delta2=_masked_mean(size, keep),
                       cc_branch_frac=jnp.mean(w))
        return loss, metrics

    def compute_loss(self, rng, observation, actions, *, train=False):
        return self.compute_loss_and_metrics(rng, observation, actions, train=train)[0]

    def _prefix(self, observation):
        obs = base_model.preprocess_observation(None, native(observation), train=False)
        prefix_tokens, prefix_mask, prefix_ar_mask = self.embed_prefix(obs)
        (prefix_out, _), kv_cache = self.PaliGemma.llm(
            [prefix_tokens, None], mask=pi0.make_attn_mask(prefix_mask, prefix_ar_mask),
            positions=jnp.cumsum(prefix_mask, axis=1)-1)
        return obs, prefix_out, prefix_mask, kv_cache

    def _denoise_cc(self, prefix_out, prefix_mask, kv_cache, noise, num_steps):
        """Native Euler loop (pi0._denoise) with delta added to every velocity."""
        dt = -1./num_steps
        batch_size = noise.shape[0]

        def step(carry):
            x_t, time = carry
            suffix_tokens, suffix_mask, suffix_ar_mask, adarms_cond = self.embed_suffix(
                None, x_t, jnp.broadcast_to(time, batch_size))
            prefix_attn = einops.repeat(prefix_mask, 'b p -> b s p', s=suffix_tokens.shape[1])
            full_attn = jnp.concatenate([prefix_attn, pi0.make_attn_mask(suffix_mask, suffix_ar_mask)], axis=-1)
            positions = jnp.sum(prefix_mask, axis=-1)[:, None]+jnp.cumsum(suffix_mask, axis=-1)-1
            (_, suffix_out), _ = self.PaliGemma.llm([None, suffix_tokens], mask=full_attn, positions=positions,
                                                   kv_cache=kv_cache, adarms_cond=[None, adarms_cond])
            hidden = suffix_out[:, -self.action_horizon:]
            v_t = self.action_out_proj(hidden)+self._delta(hidden, prefix_out, prefix_mask)
            return x_t+dt*v_t, time+dt

        return jax.lax.while_loop(lambda c: c[1] >= -dt/2, step, (noise, 1.))[0]

    def _denoise(self, *args, **kwargs):
        raise NotImplementedError('cmdchan sampling must add delta; use sample_actions/sample_and_check')

    def sample_actions(self, rng, observation, *, num_steps=10, noise=None):
        obs, prefix_out, prefix_mask, kv_cache = self._prefix(observation)
        if noise is None:
            noise = jax.random.normal(rng, (obs.state.shape[0], self.action_horizon, self.action_dim))
        return self._denoise_cc(prefix_out, prefix_mask, kv_cache, noise, num_steps)

    def sample_and_check(self, observation, noise, *, num_steps=10):
        _, prefix_out, prefix_mask, kv_cache = self._prefix(observation)
        b, n = noise.shape[:2]
        kv_cache = jax.tree.map(lambda x: jnp.repeat(x, n, axis=1), kv_cache)
        prefix_mask = jnp.repeat(prefix_mask, n, axis=0)
        prefix_out = jnp.repeat(prefix_out, n, axis=0)
        actions = self._denoise_cc(prefix_out, prefix_mask, kv_cache, noise.reshape(b*n, *noise.shape[2:]), num_steps)
        if not self.ck_queries:
            return actions.reshape(noise.shape), jnp.zeros((b, n, 3), jnp.float32)
        # Check head stays the frozen base head, applied to the channel's chunks.
        out = self._ck_predict(kv_cache, prefix_mask, actions)
        return actions.reshape(noise.shape), out.reshape(b, n, 3)


@dataclasses.dataclass(frozen=True)
class CmdChanWeightLoader:
    params_path: str
    # True: base params (FM42), channel from its zero-init. False: a trained cmdchan checkpoint.
    base_init: bool

    def load(self, reference):
        from flax import traverse_util
        from openpi.training.weight_loaders import _merge_params
        loaded = base_model.restore_params(self.params_path, restore_type=np.ndarray)
        flat = traverse_util.flatten_dict(loaded, sep='/')
        expected = traverse_util.flatten_dict(reference, sep='/')
        has_channel = any(k.startswith('cmdchan/') for k in flat)
        if has_channel == self.base_init:
            raise ValueError('base_init must load FM42 without cmdchan; trained restore must carry cmdchan')
        missing = set(expected)-set(flat)
        if any(not k.startswith('cmdchan/') for k in missing) or set(flat)-set(expected):
            raise ValueError('Checkpoint tree mismatch: '+str(sorted((set(flat) ^ set(expected)))[:8]))
        return _merge_params(loaded, reference, missing_regex='cmdchan/.*')


@dataclasses.dataclass(frozen=True)
class CmdChanTrainConfig(upstream_config.TrainConfig):
    """Only cmdchan/* trains. freeze_filter stays Nothing, so train.py never casts the base to bf16."""

    @property
    def trainable_filter(self):
        return nnx.All(nnx.Param, nnx_utils.PathRegex('cmdchan/.*'))


def add_cmdchan_to_train_config(config, *, base_init, **overrides):
    """Channel arm: frozen fp32 base, trainable channel, no EMA."""
    fields = dataclasses.asdict(config.model)
    fields.update(overrides)
    model = CmdChanPi0Config(**fields)
    loader = CmdChanWeightLoader(config.weight_loader.params_path, base_init)
    values = {f.name: getattr(config, f.name) for f in dataclasses.fields(config)}
    values.update(model=model, weight_loader=loader, ema_decay=None, freeze_filter=nnx.Nothing)
    return CmdChanTrainConfig(**values)
