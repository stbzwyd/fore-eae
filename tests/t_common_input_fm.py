"""CPU contracts for shared-input correct-target supervision; no rollout claims."""
import os
os.environ['CUDA_VISIBLE_DEVICES'] = ''
os.environ['JAX_PLATFORMS'] = 'cpu'

from pathlib import Path
import sys
import unittest

import jax
import jax.numpy as jnp
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'training'))
from loss_variants.common_input_fm import endpoint_loss, prepare_pair_inputs


class Tests(unittest.TestCase):
    def setUp(self):
        self.a = jnp.zeros((2, 3, 32), jnp.float32)
        self.b = self.a.at[:, :, 0].set(0.5)
        self.z = jnp.asarray(np.random.default_rng(19).normal(size=self.a.shape), jnp.float32)
        self.t = jnp.array([0.75, 0.9], jnp.float32)
        self.anchor = jnp.array([0, 1], jnp.int32)

    def batch(self, mode='common', **kwargs):
        values = dict(actions_a=self.a, actions_b=self.b, noise=self.z, time=self.t,
                      anchor=self.anchor, mode=mode)
        values.update(kwargs)
        return prepare_pair_inputs(**values)

    def assert_close(self, a, b, **kwargs):
        np.testing.assert_allclose(np.asarray(a), np.asarray(b), rtol=1e-5, atol=1e-6, **kwargs)

    def test_paired_control_has_original_diagonal_inputs_targets(self):
        p = self.batch('paired')
        t = self.t[:, None, None]
        np.testing.assert_array_equal(p.noisy_a, t*self.z+(1-t)*self.a)
        np.testing.assert_array_equal(p.noisy_b, t*self.z+(1-t)*self.b)
        np.testing.assert_array_equal(p.target_velocity_a, self.z-self.a)
        np.testing.assert_array_equal(p.target_velocity_b, self.z-self.b)
        self.assertFalse(np.any(p.active_pair))
        self.assertTrue(np.all(p.eligible_pair))

    def test_common_input_and_each_expert_endpoint_identity(self):
        p = self.batch()
        self.assertTrue(np.all(p.active_pair))
        np.testing.assert_array_equal(p.noisy_a, p.noisy_b)
        t = self.t[:, None, None]
        self.assert_close(p.noisy_a-t*p.target_velocity_a, self.a)
        self.assert_close(p.noisy_b-t*p.target_velocity_b, self.b)
        loss, metrics = endpoint_loss(p.target_velocity_a, p.target_velocity_b, p)
        self.assertLess(float(loss), 1e-12)
        self.assertEqual(float(metrics['common_input_max_abs_diff']), 0)

    def test_both_routes_use_identical_t_squared_fm_weight(self):
        for mode in ('paired', 'common'):
            p = self.batch(mode)
            va = p.target_velocity_a+0.25
            vb = p.target_velocity_b-0.5
            loss, _ = endpoint_loss(va, vb, p)
            expected = np.mean(np.square(np.asarray(self.t)) * 0.5*(0.25**2+0.5**2))
            self.assert_close(loss, expected)

    def test_equal_actions_reduce_to_control(self):
        p = self.batch('paired', actions_b=self.a)
        q = self.batch('common', actions_b=self.a)
        self.assertFalse(np.any(q.active_pair))
        for field in ('noisy_a', 'noisy_b', 'target_velocity_a', 'target_velocity_b'):
            np.testing.assert_array_equal(getattr(p, field), getattr(q, field))

    def test_t_one_has_exactly_the_same_fm_contract(self):
        p = self.batch('paired', time=jnp.ones(2))
        q = self.batch('common', time=jnp.ones(2))
        for field in ('noisy_a', 'noisy_b', 'target_velocity_a', 'target_velocity_b'):
            np.testing.assert_array_equal(getattr(p, field), getattr(q, field))
        self.assertTrue(np.all(q.active_pair))

    def test_padding_eighteen_dimensions_have_zero_loss_gradient(self):
        p = self.batch()
        va = p.target_velocity_a+0.25
        vb = p.target_velocity_b-0.5
        baseline, _ = endpoint_loss(va, vb, p)
        perturbed = va.at[:, :, 14:].set(jnp.nan)
        changed, _ = endpoint_loss(perturbed, vb.at[:, :, 14:].set(1e20), p)
        self.assert_close(changed, baseline)
        ga, gb = jax.grad(lambda x, y: endpoint_loss(x, y, p)[0], argnums=(0, 1))(perturbed, vb)
        self.assertTrue(np.isfinite(np.asarray(ga)).all())
        np.testing.assert_array_equal(ga[:, :, 14:], 0)
        np.testing.assert_array_equal(gb[:, :, 14:], 0)
        # Expert padding must not weaken the high-dimensional overlap gate.
        q = self.batch(actions_b=self.b.at[:, :, 14:].set(1e4))
        np.testing.assert_array_equal(p.eligible_pair, q.eligible_pair)
        np.testing.assert_array_equal(p.overlap_sq, q.overlap_sq)

    def test_short_window_masks_held_tail_loss_and_gradient(self):
        mask = jnp.array([[True, False, False], [True, True, False]])
        p = self.batch(valid_horizon_mask=mask)
        va = p.target_velocity_a
        vb = p.target_velocity_b
        bad = vb.at[0, 1:, :].set(1e10).at[1, 2:, :].set(1e10)
        loss, _ = endpoint_loss(va, bad, p)
        self.assertLess(float(loss), 1e-12)
        g = jax.grad(lambda v: endpoint_loss(va, v, p)[0])(bad)
        np.testing.assert_array_equal(g[0, 1:], 0)
        np.testing.assert_array_equal(g[1, 2:], 0)

    def test_swapping_branches_and_anchor_is_equivariant(self):
        p = self.batch()
        q = self.batch(actions_a=self.b, actions_b=self.a, anchor=1-self.anchor)
        np.testing.assert_array_equal(p.noisy_a, q.noisy_b)
        np.testing.assert_array_equal(p.target_velocity_a, q.target_velocity_b)
        np.testing.assert_array_equal(p.target_velocity_b, q.target_velocity_a)
        va, vb = p.target_velocity_a+0.2, p.target_velocity_b-0.3
        self.assert_close(endpoint_loss(va, vb, p)[0], endpoint_loss(vb, va, q)[0])

    def test_gate_uses_sum_not_rms_and_low_time_falls_back(self):
        huge = jnp.ones_like(self.b).at[:, :, 14:].set(0)
        p = self.batch(actions_b=huge, time=jnp.array([0.5, 0.49]))
        # H*14=42 differences at t=.5: SUM=42>4, whereas RMS**2=1.
        self.assert_close(p.overlap_sq[0], 42)
        self.assertFalse(np.any(p.active_pair))
        q = self.batch('paired', actions_b=huge, time=jnp.array([0.5, 0.49]))
        np.testing.assert_array_equal(p.noisy_a, q.noisy_a)
        np.testing.assert_array_equal(p.target_velocity_b, q.target_velocity_b)

    def test_invalid_pair_zero_time_empty_mask_and_bad_anchor_are_finite_fallback(self):
        variants = [dict(valid_pair=jnp.zeros(2, dtype=bool)),
                    dict(time=jnp.zeros(2)),
                    dict(valid_horizon_mask=jnp.zeros((2,3),dtype=bool)),
                    dict(anchor=jnp.array([-1, 2]))]
        for values in variants:
            p = self.batch(**values)
            self.assertFalse(np.any(p.active_pair))
            self.assertTrue(np.isfinite(np.asarray(p.target_velocity_a)).all())
            loss, metrics = endpoint_loss(p.target_velocity_a+0.1, p.target_velocity_b-0.2, p)
            self.assertTrue(np.isfinite(float(loss)))
            self.assertTrue(all(np.isfinite(float(v)) for v in metrics.values()))

    def test_real_jax_sgd_breaks_a_language_blind_diagonal_shortcut(self):
        # At fixed z=0,t=.75 the language-blind field v=-x/(1-t) exactly
        # interpolates both diagonal training points. Same-input targets expose
        # the missing language response; this is a counterexample, not a VLA eval.
        a = jnp.zeros((1, 1, 32))
        b = a.at[:, :, 0].set(1)
        kwargs = dict(actions_a=a, actions_b=b, noise=jnp.zeros_like(a),
                      time=jnp.array([0.75]), anchor=jnp.array([0]))
        diagonal = prepare_pair_inputs(**kwargs, mode='paired')
        common = prepare_pair_inputs(**kwargs, mode='common')
        params = dict(bias=jnp.zeros(32), language=jnp.zeros(32))
        def predictions(p, inputs):
            va = -4*inputs.noisy_a+p['bias']
            vb = -4*inputs.noisy_b+p['bias']+p['language']
            return va, vb
        def loss(p, inputs):return endpoint_loss(*predictions(p, inputs), inputs)[0]
        self.assertLess(float(loss(params, diagonal)), 1e-12)
        self.assertGreater(float(loss(params, common)), 0.03)
        grad = jax.grad(loss)(params, common)
        self.assertGreater(float(grad['language'][0]), 0)
        step = jax.tree.map(lambda p,g:p-0.5*g, params, grad)
        _, vb = predictions(step, common)
        endpoint_b = common.noisy_b-common.time[:,None,None]*vb
        self.assertGreater(float(endpoint_b[0,0,0]), 0)
        self.assertLess(float(endpoint_b[0,0,0]), 1)
        self.assertLess(float(loss(step, common)), float(loss(params, common)))
        def update(_, p):
            g=jax.grad(loss)(p,common)
            return jax.tree.map(lambda v,d:v-d,p,g)
        fitted=jax.lax.fori_loop(0,800,update,params)
        self.assertLess(float(loss(fitted,common)),1e-9)
        # A caption-blind shared prediction can only compromise at endpoint .5.
        blind=dict(bias=jnp.zeros(32).at[0].set(-2/3),language=jnp.zeros(32))
        self.assertGreater(float(loss(blind,common)),0.01)

    def test_unrelated_error_inflation_is_penalized_not_rewarded(self):
        p=self.batch()
        zero,_=endpoint_loss(p.target_velocity_a,p.target_velocity_b,p)
        wrong=p.target_velocity_b.at[:,:,7].add(5)
        penalty,_=endpoint_loss(p.target_velocity_a,wrong,p)
        self.assertLess(float(zero),1e-12)
        self.assertGreater(float(penalty),0.2)

    def test_jit_matches_eager_and_gradients_are_finite(self):
        eager=self.batch()
        compiled=jax.jit(lambda a,b,z,t,k:prepare_pair_inputs(a,b,z,t,anchor=k))
        p=compiled(self.a,self.b,self.z,self.t,self.anchor)
        for x,y in zip(p,eager):self.assert_close(x,y)
        f=jax.jit(lambda va,vb:endpoint_loss(va,vb,p)[0])
        grads=jax.grad(f,argnums=(0,1))(p.target_velocity_a+0.1,p.target_velocity_b-0.2)
        self.assertTrue(all(np.isfinite(np.asarray(g)).all() for g in grads))

    def test_shape_and_anchor_type_contracts(self):
        for values in (dict(time=jnp.ones((2,1))),dict(anchor=jnp.array([0.,1.])),dict(real_dims=33)):
            with self.assertRaises(ValueError):self.batch(**values)


if __name__ == '__main__':
    # Keep this tiny CPU test from provisioning a host-wide thread pool.
    if hasattr(os,'sched_getaffinity'):
        available=sorted(os.sched_getaffinity(0));os.sched_setaffinity(0,set(available[:2]))
    unittest.main()
