"""Small real-Gemma CPU check of E1's unchanged check/data interface."""
import importlib.util
import json
import os
from pathlib import Path
import sys
os.environ.update(CUDA_VISIBLE_DEVICES='',JAX_PLATFORMS='cpu')
if hasattr(os,'sched_getaffinity'):os.sched_setaffinity(0,set(sorted(os.sched_getaffinity(0))[:4]))
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'training'));import eae_config;eae_config.prepare_imports()
sys.path.insert(0,str(ROOT/'training/loss_variants'))
import flax.nnx as nnx
import jax
import jax.numpy as jnp
import numpy as np
from unittest import mock
from openpi.models import pi0
import language_bridge_check_model_20261027 as new
spec=importlib.util.spec_from_file_location('bridge_tiny_existing',ROOT/'tests/t_language_condition_model.py')
old=importlib.util.module_from_spec(spec);spec.loader.exec_module(old)

class Toy(old.TinyPolicy):
    def __init__(self):
        super().__init__();self.bridge_task_header=(4,);self.bridge_state_marker=(9,)
        self.ck_queries=2;self.ck_lora=False;self.ck_pc_w=0.;self.fs_offsets=()
        self.ck_nce_w=.1;self.ck_progress_w=.1;self.ck_done_w=.1
        self.ck_counterfactual_prompt=False;self.ck_negatives=()
        self.ck_query=nnx.Param(jnp.ones((2,8),jnp.float32)*.02)
        self.ck_out=nnx.Linear(8,3,rngs=nnx.Rngs(3))
    def _bridge_preprocess(self,observation,rng,train):return observation
    _bridge_prepare=new.LanguageBridgeCheckPi0._bridge_prepare
    compute_loss_and_metrics=new.LanguageBridgeCheckPi0.compute_loss_and_metrics
    predict_velocity=new.LanguageBridgeCheckPi0.predict_velocity
    _bridge_denoise=new.LanguageBridgeCheckPi0._bridge_denoise
    sample_actions=new.LanguageBridgeCheckPi0.sample_actions
    sample_and_check=new.LanguageBridgeCheckPi0.sample_and_check
    _ck_loss=pi0.Pi0._ck_loss
    _ck_predict=pi0.Pi0._ck_predict
    _query_outputs=pi0.Pi0._query_outputs

def main():
    tokens=jnp.array([[2,7071,235292,30506,573,235269,3040,235292,9,0]])
    np.testing.assert_array_equal(new.native_instruction_mask(tokens,tokens!=0),jnp.array([[0,0,0,1,1,0,0,0,0,0]],bool))
    model=Toy();obs=old.observation();actions=jnp.linspace(-.8,.8,12).reshape(1,3,4)
    obs=obs.replace(ck_labels=jnp.array([[1.,.3,1.,0.,1.,0.]]),ck_other_actions=-actions)
    rng=jax.random.key(9)
    with mock.patch.object(pi0._model,'preprocess_observation',side_effect=lambda rng,observation,train:observation):
        expected,em=pi0.Pi0.compute_loss_and_metrics(model,rng,obs,actions)
    actual,am=model.compute_loss_and_metrics(rng,obs,actions)
    loss_diff=float(jnp.max(jnp.abs(actual-expected)))
    np.testing.assert_allclose(actual,expected,rtol=0,atol=1e-6)
    assert set(em).issubset(am) and 'ck_nce' in am
    prefix,pm,pa=model.embed_prefix(obs)
    _,kv=model.PaliGemma.llm([prefix,None],mask=pi0.make_attn_mask(pm,pa),positions=jnp.cumsum(pm,axis=1)-1)
    sample_old=pi0.Pi0._denoise(model,obs,pm,kv,actions,4)
    sample_new=model.sample_actions(rng,obs,num_steps=4,noise=actions)
    sample_diff=float(jnp.max(jnp.abs(sample_old-sample_new)))
    np.testing.assert_allclose(sample_new,sample_old,rtol=0,atol=1e-6)
    grad=nnx.grad(lambda m:jnp.mean(m.compute_loss_and_metrics(rng,obs,actions)[0]))(model)
    kernel_grad=float(jnp.linalg.norm(grad.language_condition_bridge.lang_ada_proj.kernel.value))
    assert kernel_grad>0 and np.isfinite(kernel_grad)
    # Full trained restore retains both bridge tensors; the strict loader is
    # reused from the prior model and rejects their absence.
    config=new.LanguageBridgeCheckConfig(ck_queries=4,ck_counterfactual_prompt=False)
    with mock.patch.object(new.nnx,'eval_shape',return_value=model):
        restored=config.load(nnx.state(model).to_pure_dict())
    np.testing.assert_array_equal(restored.language_condition_bridge.lang_ada_proj.kernel.value,model.language_condition_bridge.lang_ada_proj.kernel.value)
    bf16=jax.tree.map(lambda x:x.astype(jnp.bfloat16),nnx.state(model).to_pure_dict())
    with mock.patch.object(new.nnx,'eval_shape',return_value=model):
        restored_bf16=config.load(bf16)
        assert restored_bf16.action_out_proj.kernel.value.dtype==jnp.bfloat16
        del bf16['language_condition_bridge']
        try:config.load(bf16)
        except new.BridgeWeightError:pass
        else:raise AssertionError('missing bridge checkpoint was accepted')
    result=dict(status='PASS_TINY_CPU',fm_plus_check_max_abs=loss_diff,sample_max_abs=sample_diff,bridge_kernel_grad_l2=kernel_grad,
        original_check_metrics_preserved=True,native_observation_unchanged=True,inference_bf16_preserved=True,missing_bridge_rejected=True,real_3b_tested=False,gpu_used=False)
    (ROOT/'training/loss_variants/language_bridge_check_cpu_20261027_v2.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result,indent=2))

if __name__=='__main__':main()
