"""Strict near-v15 inference restore with native no-bias None sentinels."""
import dataclasses
import logging

from flax import nnx
import flax.traverse_util
import jax
import jax.numpy as jnp

from model import NearV15Config


@dataclasses.dataclass(frozen=True)
class RestoreNearV15Config(NearV15Config):
    def load(self, params, *, remove_extra_params=False):
        if remove_extra_params:
            raise ValueError('Cannot drop trained future-conditioning weights')
        abstract = nnx.eval_shape(self.create, jax.random.key(0))
        graph, state = nnx.split(abstract)
        expected = flax.traverse_util.flatten_dict(state.to_pure_dict(), sep='/')
        loaded = flax.traverse_util.flatten_dict(params, sep='/')
        if set(expected) != set(loaded):
            raise ValueError('Inference requires full trained near-v15 parameter tree')
        nulls = []
        for key, value in loaded.items():
            reference = expected[key]
            if value is None and reference is None:
                nulls.append(key)
                continue
            if (value is None or reference is None or isinstance(value, jax.ShapeDtypeStruct)
                    or not hasattr(value, 'shape') or not hasattr(value, 'dtype')
                    or value.shape != reference.shape):
                raise ValueError('Missing/non-array/mismatched trained leaf: ' + key)
            # Native create_trained_policy restores floating arrays as BF16.
            # Preserve that supported inference cast, reject other dtype changes.
            both_float = (jnp.issubdtype(value.dtype, jnp.floating)
                          and jnp.issubdtype(reference.dtype, jnp.floating))
            if not both_float and value.dtype != reference.dtype:
                raise ValueError('Incompatible trained leaf dtype: ' + key)
        logging.info('Strict near-v15 full-tree restore: %d arrays; matching None=%s',
                     len(loaded)-len(nulls), nulls)
        state.replace_by_pure_dict(params)
        return nnx.merge(graph, state)
