"""CPU-only contracts for the NEW inference boundary; no full model allocation."""
import dataclasses
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

os.environ.update(CUDA_VISIBLE_DEVICES='', JAX_PLATFORMS='cpu')
import server_near_v15_r1 as server


class ServerContracts(unittest.TestCase):
    def test_native_e1_metadata_and_phase(self):
        for phase in server.PHASES:
            meta = server.metadata('/example/checkpoint/5000', phase)
            self.assertTrue({'checkpoint', 'variant', 'foresight', 'offsets',
                             'mlp', 'horizon', 'denoise_steps', 'check'} <= meta.keys())
            self.assertFalse(meta['foresight'])
            self.assertEqual(meta['offsets'], [])
            self.assertFalse(meta['check'])
            self.assertEqual(meta['denoise_steps'], 10)
            self.assertEqual(meta['near_v15']['internal_action_conditioning'], phase == 'FS')

    def test_plan_no_jax_import(self):
        code = "import runpy,sys;sys.argv=['server','--phase','FS','--checkpoint','/x','--port','61234','--ready','/x/ready'];runpy.run_path(" + repr(str(Path(server.__file__))) + ",run_name='__main__');assert 'jax' not in sys.modules"
        result = subprocess.run([sys.executable, '-c', code], check=True,
                                capture_output=True, text=True)
        value = json.loads(result.stdout)
        self.assertEqual(value['status'], 'PLAN')
        self.assertFalse(value['gpu'])
        self.assertFalse(value['writes'])

    def test_native_checkpoint_layout(self):
        with tempfile.TemporaryDirectory(dir=Path(server.__file__).parent / 'validation') as folder:
            root = Path(folder)
            with self.assertRaisesRegex(ValueError, 'complete checkpoint'):
                server.validate_checkpoint_layout(root)
            (root / 'params').mkdir()
            (root / 'assets').mkdir()
            server.validate_checkpoint_layout(root)
            (root / 'model.safetensors').touch()
            with self.assertRaisesRegex(ValueError, 'native JAX'):
                server.validate_checkpoint_layout(root)

    def test_real_model_configuration_without_allocation(self):
        for phase in server.PHASES:
            config = server.build_train_config(phase)
            self.assertEqual(config.model.fore_mode, phase)
            self.assertEqual(config.model.fs_offsets, (16,))
            self.assertFalse(config.model.fs_action_conditioned)
            self.assertEqual(config.model.fs_nce_w, 0)
            self.assertEqual(config.model.ck_queries, 0)
            self.assertTrue(config.model.pi05)
            self.assertEqual(config.model.action_dim, 32)
            self.assertEqual(config.model.action_horizon, 50)

    def test_strict_typed_load_full_tree_and_reject_base_only(self):
        server.build_train_config('FS')
        from flax import nnx
        import jax
        import jax.numpy as jnp
        from model import NearV15Config

        class Tiny(nnx.Module):
            def __init__(self, mode, rngs):
                self.mode = mode
                self.action_in_proj = nnx.Linear(2, 3, rngs=rngs)
                self.fs_query = nnx.Param(jnp.ones((1, 3), jnp.float32))
                self.fore_condition_proj = nnx.Linear(4, 3, rngs=rngs)

        @dataclasses.dataclass(frozen=True)
        class TinyConfig(NearV15Config):
            def create(self, rng):
                return Tiny(self.fore_mode, nnx.Rngs(rng))

        config = TinyConfig(pi05=True, **server.model_overrides('FS'))
        params = nnx.state(config.create(jax.random.key(1))).to_pure_dict()
        restored = config.load(params)
        self.assertEqual(restored.mode, 'FS')
        self.assertEqual(restored.fore_condition_proj.kernel.value.shape, (4, 3))
        with self.assertRaisesRegex(ValueError, 'full trained'):
            config.load({'action_in_proj': params['action_in_proj']})
        wrong = dict(params, fs_query=jnp.ones((2, 3)))
        with self.assertRaisesRegex(ValueError, 'mismatched'):
            config.load(wrong)
        abstract = dict(params, fs_query=jax.ShapeDtypeStruct((1, 3), jnp.float32))
        with self.assertRaisesRegex(ValueError, 'non-array'):
            config.load(abstract)


if __name__ == '__main__':
    unittest.main()
