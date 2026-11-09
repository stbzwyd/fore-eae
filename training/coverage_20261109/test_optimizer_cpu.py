"""CPU-only Muon contracts; no claims about downstream forgetting or skill."""
import os
os.environ['JAX_PLATFORMS'] = 'cpu'
os.environ['CUDA_VISIBLE_DEVICES'] = ''

import dataclasses
import unittest

from flax import nnx
import jax
import jax.numpy as jnp
import numpy as np
import optax

from muon_optimizer import (MatrixAxes, MuonAdamW, MuonOptimizerConfig, matrix_axes,
                            orthogonalized_update, parameter_labels, parameter_report)


def parameters():
    return {
        'PaliGemma': {
            'llm': {'embedder': {'input_embedding': jnp.ones((4, 6))},
                    'layers': {
                        'attn': {'q_einsum': {'w': jnp.ones((2, 2, 6, 3))},
                                 'kv_einsum': {'w': jnp.ones((2, 2, 1, 6, 3))},
                                 'qkv_einsum_1': {'w': jnp.ones((2, 3, 2, 6, 3))},
                                 'attn_vec_einsum_1': {'w': jnp.ones((2, 2, 3, 6))}},
                        'mlp': {'gating_einsum': jnp.ones((2, 2, 6, 9)), 'linear': jnp.ones((2, 9, 6))},
                        'pre_attention_norm': {'scale': jnp.ones((2, 6))}}},
            'img': {'Transformer': {'encoderblock': {
                'MultiHeadDotProductAttention_0': {
                    'query': {'kernel': jnp.ones((2, 6, 2, 3))},
                    'out': {'kernel': jnp.ones((2, 2, 3, 6))}},
                'MlpBlock_0': {'Dense_0': {'kernel': jnp.ones((2, 6, 9)), 'bias': jnp.ones((2, 9))}}}}}},
        'craft_skill': jnp.ones((32, 6)),
        'craft_state': jnp.ones((32, 6)),
        'action_out_proj': {'kernel': jnp.ones((6, 14)), 'bias': jnp.ones((14,))},
        'unrecognized_matrix': jnp.ones((6, 6)),
    }


class OptimizerContracts(unittest.TestCase):
    def test_semantic_routing(self):
        labels = parameter_labels(parameters())
        self.assertEqual(labels['craft_skill'], 'adamw')
        self.assertEqual(labels['craft_state'], 'adamw')
        self.assertEqual(labels['action_out_proj']['kernel'], 'adamw')
        self.assertEqual(labels['PaliGemma']['llm']['embedder']['input_embedding'], 'adamw')
        self.assertEqual(labels['unrecognized_matrix'], 'adamw')
        self.assertEqual(labels['PaliGemma']['llm']['layers']['attn']['q_einsum']['w'], 'muon')
        self.assertEqual(labels['PaliGemma']['llm']['layers']['pre_attention_norm']['scale'], 'adamw')
        self.assertIsNone(matrix_axes('PaliGemma/llm/layers/attn/q_einsum/w', (6, 6)))

    def test_scan_and_branch_independence(self):
        shape = (3, 2, 6, 9)
        axes = matrix_axes('PaliGemma/llm/layers/mlp/gating_einsum', shape)
        g = jax.random.normal(jax.random.PRNGKey(4), shape)
        batched = orthogonalized_update(g, axes)
        independent = jnp.stack([jnp.stack([
            orthogonalized_update(g[i, b], MatrixAxes((0,), (1,), 'single'))
            for b in range(2)]) for i in range(3)])
        np.testing.assert_allclose(batched, independent, rtol=1e-5, atol=1e-6)
        changed = g.at[0].multiply(1.7).at[0, 0, 0, 0].add(0.3)
        np.testing.assert_array_equal(batched[1:], orthogonalized_update(changed, axes)[1:])

    def test_attention_layout_and_float32(self):
        shape = (2, 3, 5, 2)
        axes = matrix_axes('PaliGemma/llm/layers/attn/q_einsum/w', shape)
        g = jax.random.normal(jax.random.PRNGKey(6), shape).astype(jnp.bfloat16)
        out = orthogonalized_update(g, axes)
        explicit = jnp.stack([orthogonalized_update(
            g[i].transpose(1, 0, 2).reshape(5, 6), MatrixAxes((0,), (1,), 'single')
        ).reshape(5, 3, 2).transpose(1, 0, 2) for i in range(2)])
        self.assertEqual(out.dtype, jnp.float32)
        np.testing.assert_allclose(out, explicit, rtol=1e-5, atol=1e-6)
        self.assertTrue(np.isfinite(out).all())

    def test_zeros_and_jit_tree(self):
        params = parameters()
        tx = MuonAdamW(weight_decay=0).create(1e-3)
        state = tx.init(params)
        zero = jax.tree.map(jnp.zeros_like, params)
        update = jax.jit(tx.update)
        for _ in range(3):
            updates, state = update(zero, state, params)
        for value in jax.tree.leaves(updates):
            np.testing.assert_array_equal(value, np.zeros(value.shape))
        grads = jax.tree.map(lambda p: jnp.arange(p.size, dtype=jnp.float32).reshape(p.shape) / 100, params)
        updates, state = update(grads, state, params)
        self.assertEqual(jax.tree.structure(updates), jax.tree.structure(params))
        for value in jax.tree.leaves(updates):
            self.assertTrue(np.isfinite(value).all())

    def test_adamw_exact_baseline_after_global_clip(self):
        params = parameters()
        grads = jax.tree.map(lambda p: jnp.full_like(p, 0.4), params)
        ours = MuonAdamW().create(lambda step: 1e-3 / (step + 1))
        baseline = optax.chain(optax.clip_by_global_norm(1), optax.adamw(
            lambda step: 1e-3 / (step + 1), b1=.9, b2=.95, eps=1e-8, weight_decay=1e-10))
        state, native_state = ours.init(params), baseline.init(params)
        for _ in range(3):
            got, state = ours.update(grads, state, params)
            expected, native_state = baseline.update(grads, native_state, params)
            for k in ('craft_skill', 'craft_state', 'unrecognized_matrix'):
                np.testing.assert_array_equal(got[k], expected[k])
            np.testing.assert_array_equal(got['action_out_proj']['kernel'], expected['action_out_proj']['kernel'])

    def test_nnx_state_and_decay_mask(self):
        params = nnx.State({'PaliGemma': {'llm': {'layers': {'mlp': {
            'linear': nnx.VariableState(nnx.Param, jnp.ones((2, 9, 6)))}}}},
            'craft_skill': nnx.VariableState(nnx.Param, jnp.ones((32, 6)))})
        tx = MuonAdamW().create(1e-3, jax.tree.map(lambda _: True, params))
        state = tx.init(params)
        updates, state = jax.jit(tx.update)(jax.tree.map(jnp.ones_like, params), state, params)
        self.assertIsInstance(updates, nnx.State)
        self.assertEqual(jax.tree.structure(updates), jax.tree.structure(params))
        for value in jax.tree.leaves(updates):
            self.assertTrue(np.isfinite(value).all())
        report = parameter_report(params)
        self.assertEqual(report['parameter_elements'], {'muon': 108, 'adamw': 192})

    def test_factory_preserves_baseline(self):
        base = MuonAdamW(b1=.91, eps=2e-8)
        cfg = MuonOptimizerConfig(base=base)
        self.assertEqual(cfg.b1, .91)
        self.assertEqual(cfg.eps, 2e-8)
        self.assertEqual(dataclasses.asdict(cfg)['consistent_rms'], .2)


if __name__ == '__main__':
    unittest.main(verbosity=2)
