"""CPU core/cache parity using real tiny dual-expert Gemma, no3B/SigLIP/GPU."""
import os
os.environ['CUDA_VISIBLE_DEVICES']='';os.environ['JAX_PLATFORMS']='cpu'
if hasattr(os,'sched_getaffinity'):os.sched_setaffinity(0,set(sorted(os.sched_getaffinity(0))[:4]))
import copy
import dataclasses
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest import mock
import numpy as np
import jax
import jax.numpy as jnp
import flax.nnx as nnx
import flax.nnx.bridge as nnx_bridge
import flax.traverse_util
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'training'));import eae_config;eae_config.prepare_imports()
sys.path.insert(0,str(ROOT/'training/loss_variants'))
from openpi.models import gemma,pi0
import language_condition_model as m
from language_condition_bridge import LanguageConditionBridge
TRACE=[]
PARITY={}


class TinyPolicy(nnx.Module):
    def __init__(self):
        rngs=nnx.Rngs(17);self.pi05=True;self.action_dim=4;self.action_horizon=3;self.insulate_language=True
        configs=[gemma.Config(width=16,depth=2,mlp_dim=32,num_heads=2,num_kv_heads=1,head_dim=4),gemma.Config(width=8,depth=2,mlp_dim=16,num_heads=2,num_kv_heads=1,head_dim=4)]
        llm=nnx_bridge.ToNNX(gemma.Module(configs=configs,embed_dtype='bfloat16',adarms=True));llm.lazy_init(rngs=rngs,method='init',use_adarms=[False,True]);self.PaliGemma=nnx.Dict(llm=llm)
        self.action_in_proj=nnx.Linear(4,8,rngs=rngs);self.time_mlp_in=nnx.Linear(8,8,rngs=rngs);self.time_mlp_out=nnx.Linear(8,8,rngs=rngs);self.action_out_proj=nnx.Linear(8,4,rngs=rngs)
        self.language_condition_bridge=LanguageConditionBridge(16,8,rngs=rngs)
        # Real pretrained AdaRMS is learned. The tiny randomly initialized norm
        # gates are allzero, so populate its real modulation kernels explicitly
        # to test language wiring instead of a trivially disabled attention net.
        state=nnx.state(self);flat=flax.traverse_util.flatten_dict(state.to_pure_dict(),sep='/');changed=[]
        for key,value in flat.items():
            if 'norm_1/' in key and key.endswith('/kernel'):
                flat[key]=jnp.sin(jnp.arange(value.size,dtype=jnp.float32).reshape(value.shape)+1)*.025;changed.append(key)
        assert changed,tuple(flat)
        state.replace_by_pure_dict(flax.traverse_util.unflatten_dict(flat,sep='/'));nnx.update(self,state)
    def _language_preprocess(self,observation,rng,train):return observation
    def embed_prefix(self,observation):
        TRACE.append('prefix')
        mask=jnp.concatenate([jnp.ones((observation.state.shape[0],2),bool),observation.tokenized_prompt_mask],axis=1)
        return observation.images['toy'].reshape(observation.state.shape[0],6,16),mask,jnp.zeros(mask.shape[1],bool)
    def embed_suffix(self,*args,**kwargs):return pi0.Pi0.embed_suffix(self,*args,**kwargs)


def observation():
    return m.base_model.Observation(state=jnp.zeros((1,4)),tokenized_prompt=jnp.array([[4,8,9,0]]),tokenized_prompt_mask=jnp.array([[1,1,1,0]],bool),images={'toy':jnp.sin(jnp.arange(96,dtype=jnp.float32).reshape(1,2,16,3)*.07)},image_masks={'toy':jnp.ones((1,),bool)})
SPAN=jnp.array([[0,1,0,0]],bool)


def old_joint(model,obs,x,time):
    prefix,pm,pa=model.embed_prefix(obs);suffix,sm,sa,condition=model.embed_suffix(obs,x,time)
    mask=jnp.concatenate([pm,sm],axis=1);ar=jnp.concatenate([pa,sa]);positions=jnp.cumsum(mask,axis=1)-1
    (_,out),_=model.PaliGemma.llm([prefix,suffix],mask=pi0.make_attn_mask(mask,ar),positions=positions,adarms_cond=[None,condition])
    return model.action_out_proj(out[:,-model.action_horizon:])


class CoreTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):cls.prototype=TinyPolicy()
    def setUp(self):self.policy=nnx.clone(self.prototype);self.obs=observation()
    def test_zero_bridge_forward_joint_vs_two_pass(self):
        x=jnp.linspace(-1,1,12).reshape(1,3,4);t=jnp.array([.73]);old=old_joint(self.policy,self.obs,x,t)
        new=m.predict_velocity_with_span(self.policy,self.obs,x,t,language_span_mask=SPAN)
        difference=float(jnp.max(jnp.abs(old-new)));PARITY['joint_vs_new_cache_max_abs']=difference;PARITY['velocity_dtype']=str(new.dtype)
        np.testing.assert_allclose(new,old,rtol=0,atol=1e-6)
        prepared,cache=m.prepare_language_prefix(self.policy,self.obs,language_span_mask=SPAN)
        self.assertTrue(all(v.dtype==jnp.bfloat16 for v in jax.tree.leaves(cache.kv_cache)))
        PARITY['kv_dtype']='bfloat16'
    def test_zero_bridge_sampling_matches_actual_old_denoise(self):
        noise=jnp.linspace(-1,1,12).reshape(1,3,4);prefix,mask,ar=self.policy.embed_prefix(self.obs)
        _,cache=self.policy.PaliGemma.llm([prefix,None],mask=pi0.make_attn_mask(mask,ar),positions=jnp.cumsum(mask,axis=1)-1)
        old=pi0.Pi0._denoise(self.policy,self.obs,mask,cache,noise,4)
        TRACE.clear();new=m.sample_actions_with_span(self.policy,jax.random.key(3),self.obs,language_span_mask=SPAN,num_steps=4,noise=noise)
        self.assertEqual(TRACE.count('prefix'),1)
        difference=float(jnp.max(jnp.abs(old-new)));PARITY['old_cache_sampling_vs_new_max_abs']=difference;PARITY['sampling_dtype']=str(new.dtype)
        np.testing.assert_allclose(new,old,rtol=0,atol=1e-6)
    def test_nonzero_bridge_changes_velocity(self):
        x=jnp.linspace(-1,1,12).reshape(1,3,4);t=jnp.array([.73])
        zero=m.predict_velocity_with_span(self.policy,self.obs,x,t,language_span_mask=SPAN)
        self.policy.language_condition_bridge.lang_ada_proj.kernel.value=jnp.ones((16,8))*.2
        changed=m.predict_velocity_with_span(self.policy,self.obs,x,t,language_span_mask=SPAN)
        self.assertGreater(float(jnp.linalg.norm(changed-zero)),0)
    def test_real_tiny_fm_gradient_reaches_bridge(self):
        x=jnp.linspace(-1,1,12).reshape(1,3,4);target=jnp.ones_like(x)*.7
        def loss(model):return jnp.mean(jnp.square(m.predict_velocity_with_span(model,self.obs,x,jnp.array([.7]),language_span_mask=SPAN)-target))
        _,grad=nnx.value_and_grad(loss)(self.policy)
        norm=float(jnp.linalg.norm(grad['language_condition_bridge']['lang_ada_proj']['kernel'].value));PARITY['tiny_fm_bridge_kernel_grad_norm']=norm
        self.assertGreater(norm,0)
    def test_old_velocity_and_sampling_calls_rejected(self):
        with self.assertRaises(m.SpanRequiredError):m.predict_velocity_with_span(self.policy,self.obs,jnp.zeros((1,3,4)),jnp.array([.7]))
        with self.assertRaises(m.SpanRequiredError):m.sample_actions_with_span(self.policy,jax.random.key(0),self.obs)
        with self.assertRaises(m.SpanRequiredError):m.LanguageConditionPi0.compute_loss_and_metrics(None,None,None)
        with self.assertRaises(m.SpanRequiredError):m.LanguageConditionPi0.flow_errors(None,None,None,None,None)
        with self.assertRaises(m.SpanRequiredError):m.LanguageConditionPi0._denoise(None,None,None,None,None,None)
        with self.assertRaises(m.UnsupportedBridgeCombination):m.LanguageConditionPi0.check_chunks(None,None,None)
        with self.assertRaises(m.UnsupportedBridgeCombination):m.LanguageConditionPi0.sample_and_check(None,None,None)
        with self.assertRaises(m.UnsupportedBridgeCombination):m.LanguageConditionPi0.predict_effects(None,None,None)
    def test_original_kv_path_remains_differentiable_with_insulated_bridge(self):
        x=jnp.linspace(-1,1,12).reshape(1,3,4)
        def f(prefix):
            obs=dataclasses.replace(self.obs,images={'toy':prefix})
            return jnp.sum(m.predict_velocity_with_span(self.policy,obs,x,jnp.array([.7]),language_span_mask=SPAN))
        norm=float(jnp.linalg.norm(jax.grad(f)(self.obs.images['toy'])))
        PARITY['original_prefix_kv_grad_norm_with_insulated_bridge']=norm
        self.assertGreater(norm,0)
    def test_auxiliary_combination_rejected(self):
        bad=dataclasses.replace(self.obs,ck_labels=jnp.zeros((1,6)))
        with self.assertRaises(m.UnsupportedBridgeCombination):m.prepare_language_prefix(self.policy,bad,language_span_mask=SPAN)
        with self.assertRaises(m.UnsupportedBridgeCombination):m.LanguageConditionConfig(ck_queries=4)
        with self.assertRaises(m.UnsupportedBridgeCombination):m.LanguageConditionConfig(fs_offsets=(10,))
        with self.assertRaises(m.UnsupportedBridgeCombination):m.LanguageConditionConfig(pi05=False)
        with self.assertRaises(m.UnsupportedBridgeCombination):m.LanguageConditionConfig().load_pytorch(None,None)
    def test_legacy_wrong_fullprefix_span_rejected(self):
        with self.assertRaises(m.SpanRequiredError):m.prepare_language_prefix(self.policy,self.obs,language_span_mask=jnp.ones((1,6),bool))
    def test_train_requires_preprocessing_rng(self):
        with self.assertRaises(ValueError):m.prepare_language_prefix(self.policy,self.obs,language_span_mask=SPAN,train=True)


class StrictWeightTests(unittest.TestCase):
    def reference(self):return {'action_out_proj':{'kernel':np.ones((2,2),np.float32)},'language_condition_bridge':{'lang_ada_proj':{'kernel':np.zeros((16,8),np.float32),'bias':np.zeros(8,np.float32)}}}
    def test_base_init_preserves_old_and_zero_new_exactly(self):
        ref=self.reference();base={'action_out_proj':{'kernel':np.arange(4,dtype=np.float32).reshape(2,2)}}
        out,report=m.merge_language_bridge_params(base,ref,mode='base_init');np.testing.assert_array_equal(out['action_out_proj']['kernel'],base['action_out_proj']['kernel']);self.assertEqual(set(report['initialized_missing']),m.BRIDGE_KEYS)
    def test_missing_main_key_not_whitelisted(self):
        with self.assertRaises(m.BridgeWeightError):m.merge_language_bridge_params({},self.reference(),mode='base_init')
    def test_trained_restore_cannot_initialize_missing_bridge(self):
        with self.assertRaises(m.BridgeWeightError):m.merge_language_bridge_params({'action_out_proj':{'kernel':np.ones((2,2),np.float32)}},self.reference())
    def test_old_model_reference_cannot_drop_bridge(self):
        ref=self.reference()
        with self.assertRaises(m.BridgeWeightError):m.merge_language_bridge_params(ref,{'action_out_proj':ref['action_out_proj']})
    def test_shape_nonfloating_dtype_and_unknown_key_rejected(self):
        ref=self.reference()
        for modify in ('shape','dtype','extra'):
            loaded=copy.deepcopy(ref)
            if modify=='shape':loaded['action_out_proj']['kernel']=np.zeros((3,2),np.float32)
            elif modify=='dtype':loaded['action_out_proj']['kernel']=np.zeros((2,2),np.int32)
            else:loaded['unexpected']={'kernel':np.zeros(1)}
            with self.assertRaises(m.BridgeWeightError):m.merge_language_bridge_params(loaded,ref)
    def test_explicit_float_cast_still_final_dtype_checked(self):
        ref=self.reference();loaded=copy.deepcopy(ref);loaded['action_out_proj']['kernel']=np.ones((2,2),np.float64)
        out,report=m.merge_language_bridge_params(loaded,ref);self.assertEqual(out['action_out_proj']['kernel'].dtype,np.float32);self.assertEqual(report['explicit_dtype_casts'],['action_out_proj/kernel'])
    def test_base_init_refuses_existing_trained_bridge(self):
        with self.assertRaises(m.BridgeWeightError):m.merge_language_bridge_params(self.reference(),self.reference(),mode='base_init')
    def test_only_original_auxiliary_allowances_remain(self):
        ref=self.reference();ref['ck_query']={'kernel':np.zeros((2,2),np.float32)}
        loaded={'action_out_proj':{'kernel':np.ones((2,2),np.float32)},'old_bad':np.zeros(1)}
        with self.assertRaises(m.BridgeWeightError):m.merge_language_bridge_params(loaded,ref,mode='base_init')
        del loaded['old_bad'];merged,report=m.merge_language_bridge_params(loaded,ref,mode='base_init');self.assertIn('ck_query/kernel',report['initialized_missing'])
    def test_config_load_never_silently_intersects_old_tree(self):
        config=m.LanguageConditionConfig()
        with self.assertRaises(m.BridgeWeightError):config.load({},remove_extra_params=True)
        toy=TinyPolicy();params=nnx.state(toy).to_pure_dict()
        with mock.patch.object(m.nnx,'eval_shape',return_value=toy):
            loaded=config.load(params)
            np.testing.assert_array_equal(nnx.state(loaded).to_pure_dict()['language_condition_bridge']['lang_ada_proj']['kernel'],params['language_condition_bridge']['lang_ada_proj']['kernel'])
            del params['language_condition_bridge']
            with self.assertRaises(m.BridgeWeightError):config.load(params)
    def test_new_constructor_reads_real_to_nnx_width_contract(self):
        def fake_old_constructor(model,config,rngs):TinyPolicy.__init__(model)
        with mock.patch.object(pi0.Pi0,'__init__',new=fake_old_constructor):
            model=m.LanguageConditionPi0(m.LanguageConditionConfig(),rngs=nnx.Rngs(4))
        self.assertEqual(model.language_condition_bridge.lang_ada_proj.kernel.value.shape,(16,8))

if __name__=='__main__':
    result=unittest.main(exit=False)
    import json
    path=ROOT/'training/loss_variants/language_condition_model_toy_metrics.json'
    path.write_text(json.dumps(dict(status='PASS_TOY_ONLY' if result.result.wasSuccessful() else 'FAILED',metrics=PARITY,actual_3b_checkpoint_parity_tested=False,gpu_used=False),indent=2)+'\n')
    raise SystemExit(0 if result.result.wasSuccessful() else 1)
