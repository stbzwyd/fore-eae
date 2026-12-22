import dataclasses
import functools
import sys
from pathlib import Path
import types
import unittest
from unittest import mock
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from t_paired_train_step import Toy, observation, nnx, jax, jnp, base, optax, nnx_utils, TrainState
from swapped_preference_20261027 import anchored_preference, masked_fm_error
import swapped_preference_runtime_20261027 as runtime


class Tests(unittest.TestCase):
    def test_reference_is_stop_gradient_and_preference_direction(self):
        w = jnp.full((2, 3), .2); l = jnp.full((2, 3), .3)
        def loss(a, b, c, d):
            return anchored_preference(a, b, c, d, jnp.ones((3,), bool), winner_sft_weight=0.)[0]
        grads = jax.grad(loss, argnums=(0, 1, 2, 3))(w, l, w, l)
        self.assertTrue(np.all(np.asarray(grads[0]) > 0))
        self.assertTrue(np.all(np.asarray(grads[1]) < 0))
        np.testing.assert_array_equal(grads[2], 0); np.testing.assert_array_equal(grads[3], 0)
        zero, _ = anchored_preference(w, l, w, l, jnp.zeros((3,), bool))
        self.assertEqual(float(zero), 0.)

    def test_padding_and_invalid_horizon_have_zero_gradient(self):
        x = jnp.ones((2, 3, 32)); target = jnp.zeros_like(x)
        valid = jnp.array([[True, True, False], [True, True, False]])
        loss = lambda v: jnp.sum(masked_fm_error(v, target, valid))
        grad = jax.grad(loss)(x)
        np.testing.assert_array_equal(grad[..., 14:], 0)
        np.testing.assert_array_equal(grad[:, 2], 0)
        altered = x.at[..., 14:].set(1e6).at[:, 2, :].set(1e6)
        self.assertEqual(float(loss(x)), float(loss(altered)))

    def test_jitted_nnx_update_keeps_separate_frozen_reference_and_export(self):
        model = Toy(); graph, params = nnx.split(model)
        tx = optax.sgd(.01)
        copied = jax.tree.map(lambda x: x.copy(), params)
        state = TrainState(step=jnp.array(0), params=params, model_def=graph,
                           tx=tx, opt_state=tx.init(params), ema_decay=.9, ema_params=copied)
        shards = jax.tree.map(lambda _: jax.sharding.SingleDeviceSharding(jax.devices()[0]), state)
        module = types.SimpleNamespace(nnx=nnx, optax=optax, nnx_utils=nnx_utils,
                    _data_loader=types.SimpleNamespace(create_data_loader=lambda *a, **k: None),
                    init_train_state=lambda *a, **k: (state, shards))
        runtime.install(module, pack='/unused', pair_batch_size=8, trace_dir='/unused')
        pref, pref_shards = module.init_train_state(None, None, None, resume=False)
        key = 'action_out_proj'
        self.assertNotEqual(pref.params[key]['kernel'].value.unsafe_buffer_pointer(),
                            pref.reference_params[key]['kernel'].value.unsafe_buffer_pointer())
        self.assertEqual(pref_shards.reference_params[key]['kernel'].value,
                         pref_shards.params[key]['kernel'].value)
        before = np.asarray(pref.params[key]['kernel'].value).copy()
        ref_before = [np.asarray(x).copy() for x in jax.tree.leaves(pref.reference_params)]
        oa, ob = observation(1), observation(2)
        aa = jnp.zeros((2, 3, 32)); ab = aa.at[..., :14].set(.01)
        batch = {'main': (oa, aa), 'pair': (oa, aa, ob, ab, jnp.ones((2, 3), bool))}
        config = types.SimpleNamespace(trainable_filter=nnx.Param)
        with mock.patch.object(base, 'preprocess_observation', side_effect=lambda rng, x, train: x):
            compiled = jax.jit(functools.partial(module.train_step, config), donate_argnums=(1,))
            updated, info = compiled(jax.random.key(4), pref, batch)
        jax.block_until_ready(updated)
        self.assertEqual(int(updated.step), 1)
        self.assertTrue(np.isfinite(float(info['loss'])))
        self.assertGreater(float(info['grad_norm']), 0.)
        self.assertFalse(np.array_equal(before, np.asarray(updated.params[key]['kernel'].value)))
        for old, new in zip(ref_before, jax.tree.leaves(updated.reference_params), strict=True):
            np.testing.assert_array_equal(old, new)
        expected = .9*before+.1*np.asarray(updated.params[key]['kernel'].value)
        np.testing.assert_allclose(updated.ema_params[key]['kernel'].value, expected, rtol=1e-6, atol=1e-7)
        from openpi.training.checkpoints import _split_params
        train_state, exported = _split_params(updated)
        self.assertIsNotNone(train_state.reference_params)
        self.assertEqual(set(exported), set(updated.params))
        self.assertNotIn('reference_params', exported)


if __name__ == '__main__':
    unittest.main()
