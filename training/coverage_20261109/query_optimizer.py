"""A query-only learning-rate multiplier, applied after Adam normalization.

Multiplying incoming gradients would mostly cancel inside Adam. Here the base
optimizer remains identical and only its final skill/state query updates change.
"""
from __future__ import annotations

import dataclasses
import math
from typing import Any

import jax
import jax.numpy as jnp
import optax

QUERY_KEYS = frozenset({'craft_skill', 'craft_state'})


def is_query_path(path):
    return any(getattr(part, 'key', getattr(part, 'name', None)) in QUERY_KEYS
               for part in path)


def scale_query_updates(multiplier: float):
    if not math.isfinite(multiplier) or multiplier <= 0:
        raise ValueError('Query LR multiplier must be finite and positive')

    def init(params):
        if not any(is_query_path(p) for p, _ in jax.tree_util.tree_flatten_with_path(params)[0]):
            raise ValueError('Query LR requested but no craft_skill/craft_state parameters exist')
        return optax.EmptyState()

    def update(updates, state, params=None):
        del params
        return jax.tree_util.tree_map_with_path(
            lambda path, x: x * jnp.asarray(multiplier, dtype=x.dtype)
            if is_query_path(path) else x, updates), state

    return optax.GradientTransformation(init, update)


@dataclasses.dataclass(frozen=True)
class QueryLRMultiplier:
    base: Any
    multiplier: float = 3.0

    def create(self, lr, weight_decay_mask=None):
        return optax.chain(self.base.create(lr, weight_decay_mask=weight_decay_mask),
                           scale_query_updates(self.multiplier))
