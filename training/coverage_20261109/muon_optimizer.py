# Copyright 2025 DeepMind Technologies Limited. All Rights Reserved.
# Portions derived from Optax, licensed under Apache-2.0; see vendor/OPTAX_LICENSE.
# Momentum/NS recipe follows KellerJordan/Muon (MIT); see vendor/KELLER_MUON_LICENSE.
"""Optax 0.2.4-compatible, semantic-axis Muon + baseline AdamW for OpenPI.

This is an opt-in optimizer config, not a modification to the shared environment.
Only recognized Transformer linear maps receive Muon. All other parameters use
the unchanged AdamW recipe, including query tables, embeddings and output heads.
See vendor/README.md for pinned sources and the deliberate float32 NS adaptation.
"""
from __future__ import annotations

import dataclasses
import math
import re
from typing import Any, NamedTuple

import jax
import jax.numpy as jnp
import optax


@dataclasses.dataclass(frozen=True)
class MatrixAxes:
    reduction: tuple[int, ...]
    output: tuple[int, ...]
    family: str


def path_name(path) -> str:
    parts = [str(getattr(k, 'key', getattr(k, 'name', getattr(k, 'idx', k)))) for k in path]
    if parts and parts[-1] == 'value':
        parts.pop()
    return '/'.join(parts)


def matrix_axes(path, shape) -> MatrixAxes | None:
    """Recognize actual Gemma/SigLIP linear map layouts, never by rank alone.

    Unlisted axes are independent batches. In particular scanned depth and
    fused K/V or gated-MLP branches never become a matrix dimension.
    """
    name = path if isinstance(path, str) else path_name(path)
    n = len(shape)
    if '/llm/layers/' in '/' + name:
        if re.search(r'/attn/q_einsum(?:_\d+)?/w$', name) and n == 4:
            return MatrixAxes((2,), (1, 3), 'gemma_query')
        if re.search(r'/attn/(?:kv|qkv)_einsum(?:_\d+)?/w$', name) and n == 5:
            return MatrixAxes((3,), (2, 4), 'gemma_key_value')
        if re.search(r'/attn/attn_vec_einsum(?:_\d+)?/w$', name) and n == 4:
            return MatrixAxes((1, 2), (3,), 'gemma_attention_output')
        if re.search(r'/mlp(?:_\d+)?/gating_einsum$', name) and n == 4:
            return MatrixAxes((2,), (3,), 'gemma_gated_mlp')
        if re.search(r'/mlp(?:_\d+)?/linear$', name) and n == 3:
            return MatrixAxes((1,), (2,), 'gemma_mlp_output')
    # SigLIP's scanned and non-scanned block names are different by construction.
    block = re.search(r'/img/Transformer/(encoderblock(?:_\d+)?)/(.+)$', '/' + name)
    if block:
        scan = int(block.group(1) == 'encoderblock')
        suffix = block.group(2)
        if re.fullmatch(r'MlpBlock_\d+/Dense_\d+/kernel', suffix) and n == 2 + scan:
            return MatrixAxes((scan,), (scan + 1,), 'siglip_mlp')
        if re.fullmatch(r'MultiHeadDotProductAttention_\d+/(query|key|value)/kernel', suffix) and n == 3 + scan:
            return MatrixAxes((scan,), (scan + 1, scan + 2), 'siglip_attention_qkv')
        if re.fullmatch(r'MultiHeadDotProductAttention_\d+/out/kernel', suffix) and n == 3 + scan:
            return MatrixAxes((scan, scan + 1), (scan + 2,), 'siglip_attention_output')
    return None


def parameter_labels(params):
    return jax.tree_util.tree_map_with_path(
        lambda path, p: 'muon' if matrix_axes(path, p.shape) is not None else 'adamw', params)


def parameter_report(params) -> dict:
    """Small shape-only report; also usable on jax.eval_shape-produced NNX State."""
    rows = []
    totals = {'muon': 0, 'adamw': 0}
    for path, p in jax.tree_util.tree_flatten_with_path(params)[0]:
        axes = matrix_axes(path, p.shape)
        label = 'muon' if axes else 'adamw'
        totals[label] += math.prod(p.shape)
        rows.append(dict(path=path_name(path), shape=list(p.shape), optimizer=label,
                         axes=dataclasses.asdict(axes) if axes else None))
    return {'parameter_elements': totals, 'leaves': rows,
            'fallback': 'Every unmatched path/shape uses AdamW; no rank-only routing.'}


def orthogonalized_update(g, axes: MatrixAxes, *, ns_steps=5, rms=0.2, eps=1e-7):
    """Batched NS, float32 throughout, restoring the exact parameter layout."""
    batch = tuple(i for i in range(g.ndim) if i not in axes.reduction + axes.output)
    order = batch + axes.reduction + axes.output
    shape = tuple(g.shape[i] for i in order)
    m = math.prod(g.shape[i] for i in axes.reduction)
    n = math.prod(g.shape[i] for i in axes.output)
    x = jnp.transpose(g.astype(jnp.float32), order).reshape((-1, m, n))
    transposed = m > n
    if transposed:
        x = jnp.swapaxes(x, -1, -2)
    x = x / (jnp.linalg.norm(x, axis=(-2, -1), keepdims=True) + eps)

    def iteration(_, x):
        a = x @ jnp.swapaxes(x, -1, -2)
        b = -4.7750 * a + 2.0315 * (a @ a)
        return 3.4445 * x + b @ x

    x = jax.lax.fori_loop(0, ns_steps, iteration, x)
    if transposed:
        x = jnp.swapaxes(x, -1, -2)
    x = x * (rms * math.sqrt(max(m, n)))
    inverse = tuple(order.index(i) for i in range(g.ndim))
    return jnp.transpose(x.reshape(shape), inverse)


class MuonState(NamedTuple):
    momentum: Any


def scale_by_semantic_muon(*, momentum=0.95, nesterov=True, ns_steps=5, rms=0.2):
    def init_fn(params):
        return MuonState(jax.tree_util.tree_map(lambda p: jnp.zeros_like(p, dtype=jnp.float32), params))

    def update_fn(updates, state, params=None):
        del params
        mu = jax.tree_util.tree_map(
            lambda m, g: momentum * m + (1.0 - momentum) * g.astype(jnp.float32),
            state.momentum, updates)
        direction = jax.tree_util.tree_map(
            lambda m, g: momentum * m + (1.0 - momentum) * g.astype(jnp.float32), mu, updates
        ) if nesterov else mu

        def one(path, g):
            axes = matrix_axes(path, g.shape)
            if axes is None:
                raise ValueError('Unrecognized parameter entered Muon partition: ' + path_name(path))
            return orthogonalized_update(g, axes, ns_steps=ns_steps, rms=rms)

        return jax.tree_util.tree_map_with_path(one, direction), MuonState(mu)

    return optax.GradientTransformation(init_fn, update_fn)


@dataclasses.dataclass(frozen=True)
class MuonAdamW:
    """Drop-in OpenPI OptimizerConfig; common schedule and one global clip."""
    b1: float = 0.9
    b2: float = 0.95
    eps: float = 1e-8
    weight_decay: float = 1e-10
    clip_gradient_norm: float = 1.0
    momentum: float = 0.95
    nesterov: bool = True
    ns_steps: int = 5
    consistent_rms: float = 0.2

    def create(self, lr, weight_decay_mask=None):
        if self.ns_steps < 1 or not 0 <= self.momentum < 1 or self.consistent_rms <= 0:
            raise ValueError('Invalid Muon recipe')
        muon = optax.chain(
            scale_by_semantic_muon(momentum=self.momentum, nesterov=self.nesterov,
                                   ns_steps=self.ns_steps, rms=self.consistent_rms),
            optax.add_decayed_weights(self.weight_decay, mask=weight_decay_mask),
            optax.scale_by_learning_rate(lr),
        )
        adamw = optax.adamw(lr, b1=self.b1, b2=self.b2, eps=self.eps,
                           weight_decay=self.weight_decay, mask=weight_decay_mask)
        return optax.chain(optax.clip_by_global_norm(self.clip_gradient_norm),
                           optax.multi_transform({'muon': muon, 'adamw': adamw}, parameter_labels))


def MuonOptimizerConfig(*, base=None, **kwargs):
    """Convenience factory preserving the baseline's AdamW settings."""
    common = {} if base is None else {
        k: getattr(base, k) for k in ('b1', 'b2', 'eps', 'weight_decay', 'clip_gradient_norm')}
    return MuonAdamW(**(common | kwargs))
