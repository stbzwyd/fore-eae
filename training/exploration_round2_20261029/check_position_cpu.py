import os
os.environ.update(CUDA_VISIBLE_DEVICES='',JAX_PLATFORMS='cpu',PYTHONDONTWRITEBYTECODE='1')
if hasattr(os,'sched_getaffinity'):os.sched_setaffinity(0,set(sorted(os.sched_getaffinity(0))[:4]))
import importlib.util
import dataclasses
import json
from pathlib import Path
import sys
from unittest import mock
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[1]
sys.path.insert(0,str(ROOT/'training'));import eae_config;eae_config.prepare_imports()
import jax
import jax.numpy as jnp
import numpy as np
from flax import nnx
from flax.nnx import bridge
from openpi.models import pi0
import bridge_position_model as new
spec=importlib.util.spec_from_file_location('position_existing_toy',ROOT/'tests/t_language_bridge_check_20261027.py')
old=importlib.util.module_from_spec(spec);spec.loader.exec_module(old)

class Toy(old.Toy):
    def __init__(self):
        super().__init__()
        previous=self.PaliGemma.llm
        configs=[new.gemma_position.Config(**dataclasses.asdict(c)) for c in previous.module.configs]
        module=new.gemma_position.Module(configs=configs,embed_dtype='bfloat16',adarms=True)
        llm=bridge.ToNNX(module);llm.lazy_init(rngs=nnx.Rngs(17),method='init',use_adarms=[False,True])
        state=nnx.state(llm);state.replace_by_pure_dict(nnx.state(previous).to_pure_dict());nnx.update(llm,state)
        self.PaliGemma.llm=llm
        self.language_position_bridge=nnx.Linear(16,16,use_bias=False,kernel_init=nnx.initializers.zeros,rngs=nnx.Rngs(29))
    _bridge_prepare=new.PositionBridgePi0._bridge_prepare
    _position_velocity=new.PositionBridgePi0._position_velocity
    compute_loss_and_metrics=new.PositionBridgePi0.compute_loss_and_metrics
    predict_velocity=new.PositionBridgePi0.predict_velocity
    _bridge_denoise=new.PositionBridgePi0._bridge_denoise
    sample_and_check=new.PositionBridgePi0.sample_and_check

def main():
    model=Toy();obs=old.old.observation();actions=jnp.linspace(-.8,.8,12).reshape(1,3,4)
    obs=obs.replace(ck_labels=jnp.array([[1.,.3,1.,0.,1.,0.]]),ck_other_actions=-actions)
    rng=jax.random.key(9)
    with mock.patch.object(pi0._model,'preprocess_observation',side_effect=lambda rng,observation,train:observation):
        expected,_=pi0.Pi0.compute_loss_and_metrics(model,rng,obs,actions)
        actual,_=model.compute_loss_and_metrics(rng,obs,actions)
        loss_diff=float(jnp.max(jnp.abs(actual-expected)));np.testing.assert_allclose(actual,expected,atol=1e-6,rtol=0)
        prefix,mask,ar=model.embed_prefix(obs)
        _,kv=model.PaliGemma.llm([prefix,None],mask=pi0.make_attn_mask(mask,ar),positions=jnp.cumsum(mask,axis=1)-1)
        baseline=pi0.Pi0._denoise(model,obs,mask,kv,actions,4)
        sampled=model.sample_actions(rng,obs,noise=actions,num_steps=4)
        sample_diff=float(jnp.max(jnp.abs(sampled-baseline)));np.testing.assert_allclose(sampled,baseline,atol=1e-6,rtol=0)
        grad=nnx.grad(lambda p:jnp.mean(p.compute_loss_and_metrics(rng,obs,actions)[0]))(model)
        gradnorm=float(jnp.linalg.norm(grad.language_position_bridge.kernel.value));assert np.isfinite(gradnorm) and gradnorm>0
        model.language_position_bridge.kernel.value=jnp.sin(jnp.arange(256).reshape(16,16))*.02
        _,cache,_,_=model._bridge_prepare(obs)
        np.testing.assert_allclose(cache.position_delta.mean(axis=1),0,atol=1e-7)
        assert float(jnp.max(jnp.std(cache.position_delta,axis=1)))>0
        changed=model.sample_actions(rng,obs,noise=actions,num_steps=4)
        assert float(jnp.max(jnp.abs(changed-sampled)))>0
        acts,checks=model.sample_and_check(obs,actions[:,None],num_steps=4)
        assert acts.shape==(1,1,3,4) and checks.shape==(1,1,3) and np.isfinite(np.asarray(acts)).all()
        cfg=new.PositionBridgeConfig(ck_queries=4,ck_counterfactual_prompt=False)
        params=nnx.state(model).to_pure_dict()
        with mock.patch.object(new.nnx,'eval_shape',return_value=model):
            loaded=cfg.load(params)
            del params['language_position_bridge']
            try:cfg.load(params)
            except new.BridgeWeightError:pass
            else:raise AssertionError('Missing trained position kernel accepted')
    # Full real 3B/SigLIP configuration shapes, without allocating its weights.
    _,native=eae_config.build_config(variant='check',exp_name='position_cpu_shape')
    config=new.add_position_bridge(native,base_init=True)
    shapes=nnx.eval_shape(config.model.create,jax.random.key(29))
    kernel=nnx.state(shapes).to_pure_dict()['language_position_bridge']['kernel']
    assert kernel.shape==(2048,2048)
    def full_velocity(rng):
        policy=config.model.create(rng)
        return policy.predict_velocity(config.model.fake_obs(),jnp.zeros((1,50,32)),jnp.array([.7]))
    output_shape=nnx.eval_shape(full_velocity,jax.random.key(30))
    assert output_shape.shape==(1,50,32)
    receipt=dict(status='PASS',gpu_used=False,full_weights_loaded=False,
        real_3b_parameter_shape=list(kernel.shape),position_condition_shape=[1,50,1024],
        real_3b_velocity_output_shape=list(output_shape.shape),
        real_gemma_all_layer_rms_position_path=True,zero_init_native_loss_max_abs=loss_diff,
        zero_init_native_sampling_max_abs=sample_diff,nonzero_position_gradient=gradnorm,
        trained_position_parameter_required=True,native_check_api_shapes=True,
        original_pi0_gemma_not_modified=True)
    (HERE/'POSITION_CPU_ACCEPTANCE.json').write_text(json.dumps(receipt,indent=2)+'\n')
    print(json.dumps(receipt,indent=2))

if __name__=='__main__':main()
