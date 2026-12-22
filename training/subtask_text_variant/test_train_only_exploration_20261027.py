"""Minimal CPU contracts and one actual tiny-Gemma optimizer update."""
import os
os.environ.update(CUDA_VISIBLE_DEVICES='', JAX_PLATFORMS='cpu', OMP_NUM_THREADS='2', OPENBLAS_NUM_THREADS='2')
if hasattr(os, 'sched_getaffinity'):
    os.sched_setaffinity(0, set(sorted(os.sched_getaffinity(0))[:4]))

from pathlib import Path
import json
import tempfile
from types import SimpleNamespace
import unittest
import sys

import flax.nnx as nnx
import flax.nnx.bridge as nnx_bridge
import jax
import jax.numpy as jnp
import numpy as np
import optax

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT/'training'))
import eae_config
eae_config.prepare_imports()
from openpi.models import gemma, model as base
from openpi.shared import nnx_utils
from openpi.training.utils import TrainState
import fixed_text_ce_20261027 as fixed
import train_only_runtime_20261027 as runtime
from text_ce_jax import prefix_lm_attention
import launch_text_ce_exploration_20261027 as launch

METRICS = {}


class TinyTokenizer:
    def bos_id(self): return 1
    def eos_id(self): return 2
    def pad_id(self): return 0
    def encode(self, text, add_bos=False, add_eos=False):
        ids = [3 + (sum(map(ord, x)) % 29) for x in text.split()]
        return ([1] if add_bos else []) + ids + ([2] if add_eos else [])


class TinyImage(nnx.Module):
    def __init__(self, rngs): self.proj = nnx.Linear(3, 16, rngs=rngs)
    def __call__(self, image, train=False):
        return self.proj(jnp.mean(image, axis=(1, 2)))[:, None, :], None


class TinyPolicy(nnx.Module):
    def __init__(self):
        rngs = nnx.Rngs(9247)
        configs = [gemma.Config(width=16, depth=1, mlp_dim=32, num_heads=2, num_kv_heads=1, head_dim=4),
                   gemma.Config(width=8, depth=1, mlp_dim=16, num_heads=2, num_kv_heads=1, head_dim=4)]
        llm = nnx_bridge.ToNNX(gemma.Module(configs=configs, embed_dtype='float32', adarms=True))
        llm.lazy_init(rngs=rngs, method='init', use_adarms=[False, True])
        self.PaliGemma = nnx.Dict(llm=llm, img=TinyImage(rngs))
        self.action_head = nnx.Linear(14, 14, rngs=rngs)
        self.deterministic = True

    def compute_loss_and_metrics(self, rng, observation, actions, train=False):
        noise = jax.random.normal(rng, actions.shape)
        pred = self.action_head(actions)
        fm = jnp.mean((pred - noise) ** 2, axis=-1)
        return fm, dict(fm_loss=jnp.mean(fm))


class ExplorationTests(unittest.TestCase):
    def test_fixed_shapes_shift_causal_and_padding(self):
        first = fixed.pack_fixed(TinyTokenizer(), ['pick object'], np.zeros((1, 14)), ['grasp left'],
                                 question_slots=40, answer_slots=8)
        second = fixed.pack_fixed(TinyTokenizer(), ['pick object'], np.zeros((1, 14)), ['place object here'],
                                  question_slots=40, answer_slots=8)
        self.assertEqual(first.token_ids.shape, second.token_ids.shape)
        self.assertEqual(first.target_ids.shape, (1, 8))
        n = int(first.question_mask.sum())
        self.assertEqual(int(first.predictor_text_positions[0, 0]), n-1)
        attn, _ = prefix_lm_attention(jax.tree.map(jnp.asarray, first), jnp.ones((1, 1), bool))
        self.assertFalse(bool(attn[0, n, n+1]))
        self.assertTrue(bool(attn[0, n+1, n+1]))
        logits = jnp.zeros((1, 8, 64))
        loss, _ = fixed.masked_ce(logits, first)
        changed = first._replace(target_ids=np.where(first.target_valid, first.target_ids, 63))
        other, _ = fixed.masked_ce(logits, changed)
        np.testing.assert_array_equal(loss, other)
        self.assertEqual(int(first.target_ids[0, first.target_counts[0]-1]), TinyTokenizer().eos_id())

    def test_annotated_frame_join_is_half_open(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root/'captions.json').write_text(json.dumps({'task/0':[dict(start=1,end=3,caption='grasp')]}))
            (root/'index.json').write_text(json.dumps({'episodes':{'task/0':dict(lerobot_start=0,lerobot_episode=7)}}))
            np.savez(root/'lowdim.npz', episode=np.array([7,7,7,7]))
            frames, lookup, labels = runtime.annotated_frames(root, root/'lowdim.npz', 4)
            np.testing.assert_array_equal(frames, [1,2])
            self.assertEqual(int(lookup[3]), -1)
            self.assertEqual(labels[0]['caption'], 'grasp')

    def test_loader_preserves_main_examples(self):
        main = [object(), object()]
        class Original:
            def __iter__(self): return iter(main)
            def data_config(self): return 'unchanged'
        stream = SimpleNamespace(next=lambda: 'text')
        loader = runtime.AugmentedLoader(Original(), stream)
        outputs = list(loader)
        self.assertIs(outputs[0]['main'], main[0])
        self.assertIs(outputs[1]['main'], main[1])
        self.assertEqual(loader.data_config(), 'unchanged')

    def test_plan_preserves_push_recipe(self):
        args = launch.parse_args(['--mode','plan'])
        argv = launch.forwarded_argv(args)
        self.assertEqual(argv[argv.index('--steps')+1], '5000')
        self.assertEqual(argv[argv.index('--cf-fraction')+1], '.25')
        self.assertIn('ck_pc_w=0.0', argv)
        self.assertNotIn('--resume', argv)

    def test_actual_tiny_gemma_joint_optimizer_step(self):
        self.assertEqual(jax.default_backend(), 'cpu')
        policy = TinyPolicy()
        image = jnp.linspace(-.8,.8,224*224*3).reshape(1,224,224,3)
        obs = base.Observation(images={k:image for k in base.IMAGE_KEYS},
                               image_masks={k:jnp.ones((1,),bool) for k in base.IMAGE_KEYS},
                               state=jnp.zeros((1,14)))
        text = jax.tree.map(jnp.asarray, fixed.pack_fixed(TinyTokenizer(), ['pick object'], np.zeros((1,14)),
                                                          ['grasp left'], question_slots=40, answer_slots=4))
        actions = jnp.ones((1,2,14))*.1
        graph, params = nnx.split(policy)
        tx = optax.sgd(1e-3)
        state = TrainState(step=0, params=params, model_def=graph, opt_state=tx.init(params), tx=tx,
                           ema_decay=.9, ema_params=params)
        train_module = SimpleNamespace(nnx=nnx,optax=optax,nnx_utils=nnx_utils,
                                       _data_loader=SimpleNamespace(create_data_loader=lambda *_a,**_kw: None))
        runtime.install(train_module, ce_weight=.01, ce_batch_size=1, trace_dir='unused',
                        steps_dir='unused', lowdim='unused', question_slots=40, answer_slots=4)
        rng = jax.random.key(18)
        expected_fm = policy.compute_loss_and_metrics(jax.random.fold_in(rng, 0), obs, actions, train=True)[1]['fm_loss']
        updated, metrics = train_module.train_step(SimpleNamespace(trainable_filter=nnx.Param), rng, state,
                                                   dict(main=(obs,actions),text=(obs,text)))
        jax.block_until_ready(updated)
        self.assertEqual(int(updated.step),1)
        np.testing.assert_array_equal(metrics['fm_loss'], expected_fm)
        for metric in ('loss','fm_loss','text_ce','grad_norm','param_norm'):
            self.assertTrue(np.isfinite(float(metrics[metric])))
        old_leaves = jax.tree.leaves(params)
        new_leaves = jax.tree.leaves(updated.params)
        self.assertEqual(len(old_leaves), len(new_leaves))
        deltas = [float(jnp.max(jnp.abs(a-b))) for a,b in zip(old_leaves,new_leaves)]
        self.assertGreater(max(deltas),0)
        ema_deltas = [float(jnp.max(jnp.abs(a-b))) for a,b in zip(jax.tree.leaves(params),jax.tree.leaves(updated.ema_params))]
        self.assertGreater(max(ema_deltas),0)
        METRICS.update({k:float(metrics[k]) for k in ('loss','fm_loss','text_ce','grad_norm','param_norm')})
        METRICS.update(optimizer_steps=1, main_rng_loss_exact=True, parameter_leaves_unchanged=len(old_leaves),
                       max_parameter_update=max(deltas), max_ema_update=max(ema_deltas))


if __name__ == '__main__':
    result = unittest.main(exit=False, verbosity=2).result
    target = ROOT/'validation/subtask_text_exploration_20261027'
    target.mkdir(parents=True,exist_ok=True)
    (target/'tiny_cpu_metrics.json').write_text(json.dumps(dict(status='PASS' if result.wasSuccessful() else 'FAIL',
                                                               tests=result.testsRun, backend='cpu', **METRICS),indent=2))
    raise SystemExit(0 if result.wasSuccessful() else 1)
