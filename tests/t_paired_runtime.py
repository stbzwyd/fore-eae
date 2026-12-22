import os
os.environ['CUDA_VISIBLE_DEVICES']='';os.environ['JAX_PLATFORMS']='cpu'
if hasattr(os,'sched_getaffinity'):os.sched_setaffinity(0,set(sorted(os.sched_getaffinity(0))[:4]))
import copy
import dataclasses
from pathlib import Path
import sys
import types
import unittest
from unittest import mock
import numpy as np
import jax
import jax.numpy as jnp
from flax import nnx
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'training'));import eae_config;eae_config.prepare_imports()
sys.path.insert(0,str(ROOT/'training/loss_variants'))
import policy_endpoint as pe
import paired_runtime as runtime
from openpi.models import model as base


def observation(token=1):
    return base.Observation(images={'base_0_rgb':jnp.zeros((2,8,8,3))},image_masks={'base_0_rgb':jnp.ones((2,),bool)},
         state=jnp.zeros((2,32)),tokenized_prompt=jnp.full((2,2),token,jnp.int32),tokenized_prompt_mask=jnp.ones((2,2),bool))


class LLM(nnx.Module):
    def __call__(self,inputs,**kw):
        p,s=inputs
        return (p,s+jnp.mean(p,axis=1,keepdims=True)),None


class Toy(nnx.Module):
    def __init__(self):
        self.action_horizon=3;self.action_out_proj=nnx.Linear(32,32,rngs=nnx.Rngs(11));self.PaliGemma=nnx.Dict(llm=LLM())
        self.check_head=nnx.Param(jnp.ones((3,)))
    def embed_prefix(self,obs):
        values=jnp.repeat(obs.tokenized_prompt.astype(jnp.float32)[...,None],32,axis=-1)
        return values,obs.tokenized_prompt_mask,jnp.array([False,False])
    def embed_suffix(self,obs,x,time):
        return x,jnp.ones(x.shape[:2],bool),jnp.array([True,False,False]),None


class Tests(unittest.TestCase):
    def test_shared_contract_accepts_only_language_change(self):
        a,b=observation(1),observation(2);pe.assert_shared_inputs(a,b)
        for changed in [dataclasses.replace(b,state=jnp.ones((2,32))),
                        dataclasses.replace(b,images={'base_0_rgb':jnp.ones((2,8,8,3))}),
                        dataclasses.replace(b,ck_labels=jnp.zeros((2,6)))]:
            with self.assertRaises(ValueError):pe.assert_shared_inputs(a,changed)
    def test_augmentation_called_once_and_shared(self):
        a,b=observation(1),observation(2)
        def augment(rng,obs,train):return dataclasses.replace(obs,images={k:v+.125 for k,v in obs.images.items()})
        with mock.patch.object(base,'preprocess_observation',side_effect=augment) as fn:
            aa,bb=pe.coupled_observations(a,b,jax.random.key(4),train=True)
            self.assertEqual(fn.call_count,1);self.assertIs(aa.images,bb.images);np.testing.assert_array_equal(bb.tokenized_prompt,b.tokenized_prompt)
    def test_true_action_path_gradients_and_no_check_head_gradient(self):
        model=Toy();batch=(observation(1),jnp.zeros((2,3,32)),observation(2),jnp.concatenate([jnp.ones((2,3,14))*.01,jnp.zeros((2,3,18))],axis=-1),jnp.ones((2,3),bool))
        with mock.patch.object(base,'preprocess_observation',side_effect=lambda rng,x,train:x):
            for mode in ('paired','common'):
                (loss,metrics),grads=nnx.value_and_grad(lambda m:runtime.auxiliary_loss(m,batch,jax.random.key(15),mode=mode),has_aux=True)(model)
                self.assertTrue(np.isfinite(float(loss)));self.assertGreater(float(jnp.linalg.norm(grads['action_out_proj']['kernel'].value)),0)
                np.testing.assert_array_equal(grads['check_head'].value,0)
                self.assertEqual(float(metrics['pair_common_input_max_abs_diff']),0)
    def test_weight_zero_preserves_old_function_objects(self):
        step=lambda *x:None;create=lambda *x:None
        module=types.SimpleNamespace(train_step=step,_data_loader=types.SimpleNamespace(create_data_loader=create))
        runtime.install(module,pack='/does/not/exist',mode='common',pair_weight=0,pair_batch_size=8,trace_dir='/unused')
        self.assertIs(module.train_step,step);self.assertIs(module._data_loader.create_data_loader,create)

if __name__=='__main__':unittest.main()
