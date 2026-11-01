"""CPU: real tiny Gemma cache sampling, no-guidance parity and CFG response."""
import os
os.environ.update(CUDA_VISIBLE_DEVICES='',JAX_PLATFORMS='cpu',OMP_NUM_THREADS='2',OPENBLAS_NUM_THREADS='1')
if hasattr(os,'sched_getaffinity'):os.sched_setaffinity(0,set(sorted(os.sched_getaffinity(0))[:4]))
from pathlib import Path
import sys
import dataclasses
import unittest
from unittest import mock
import numpy as np
import jax
import jax.numpy as jnp

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'tests'))
import t_language_condition_model as tiny
from language_cfg_20261027 import LanguageCFG


class Policy(tiny.TinyPolicy):
    sample_actions=tiny.pi0.Pi0.sample_actions
    _denoise=tiny.pi0.Pi0._denoise
    def embed_prefix(self,obs):
        image=obs.images['toy'].reshape(obs.state.shape[0],6,16)[:,:2]
        text=self.PaliGemma.llm(obs.tokenized_prompt,method='embed')
        mask=jnp.concatenate([jnp.ones((obs.state.shape[0],2),bool),obs.tokenized_prompt_mask],axis=1)
        return jnp.concatenate([image.astype(text.dtype),text],axis=1),mask,jnp.zeros(mask.shape[1],bool)


class Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):cls.model=Policy()
    def setUp(self):
        self.obs=tiny.observation()
        self.null=dataclasses.replace(self.obs,tokenized_prompt=jnp.array([[4,0,0,0]]),
            tokenized_prompt_mask=jnp.array([[1,0,0,0]],bool))
        self.noise=jnp.linspace(-1,1,12).reshape(1,3,4)
        self.patch=mock.patch.object(tiny.m.base_model,'preprocess_observation',lambda rng,obs,train=False:obs)
        self.patch.start();self.addCleanup(self.patch.stop)
    def test_scale_one_exact_original_sampling(self):
        old=self.model.sample_actions(jax.random.key(0),self.obs,noise=self.noise,num_steps=3)
        new=LanguageCFG(self.model,1).sample_actions(jax.random.key(0),self.obs,self.null,noise=self.noise,num_steps=3)
        np.testing.assert_array_equal(new,old)
    def test_scale_zero_exact_null_sampling(self):
        old=self.model.sample_actions(jax.random.key(0),self.null,noise=self.noise,num_steps=3)
        new=LanguageCFG(self.model,0).sample_actions(jax.random.key(0),self.obs,self.null,noise=self.noise,num_steps=3)
        np.testing.assert_array_equal(new,old)
    def test_guidance_changes_real_model_sample_and_is_finite(self):
        old=LanguageCFG(self.model,1).sample_actions(jax.random.key(0),self.obs,self.null,noise=self.noise,num_steps=3)
        new=LanguageCFG(self.model,1.5).sample_actions(jax.random.key(0),self.obs,self.null,noise=self.noise,num_steps=3)
        self.assertTrue(np.isfinite(new).all())
        self.assertGreater(float(jnp.linalg.norm(new-old)),1e-6)


if __name__=='__main__':unittest.main()
