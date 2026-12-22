"""Position-dependent language conditioning; private Gemma, original policy/check."""
import dataclasses
import importlib.util
from pathlib import Path
import sys
from typing import NamedTuple

import flax.nnx as nnx
import flax.traverse_util
import jax
import jax.numpy as jnp
import numpy as np
from openpi.models import model as base
from openpi.models import pi0 as original_pi0
from openpi.shared import download

HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[1]
sys.path.insert(0,str(ROOT/'training/loss_variants'))
from language_bridge_check_model_20261027 import LanguageBridgeCheckConfig,LanguageBridgeCheckPi0,native_instruction_mask
from language_condition_bridge import LanguageConditionBridge
from language_condition_model import merge_language_bridge_params,BridgeWeightError
import gemma_position

# Separate Python module globals route this subclass's constructor to the NEW
# Gemma. No process-global mutation of the original Pi0/Gemma is performed.
spec=importlib.util.spec_from_file_location('_round2_private_pi0',original_pi0.__file__)
private=importlib.util.module_from_spec(spec);spec.loader.exec_module(private)
private._gemma=gemma_position


def position_basis(horizon):
    x=jnp.linspace(-1.,1.,horizon,dtype=jnp.float32)
    first=x-jnp.mean(x);first=first/jnp.sqrt(jnp.mean(first**2))
    second=x*x-jnp.mean(x*x)
    second=second-jnp.mean(second*first)*first
    second=second/jnp.sqrt(jnp.mean(second**2))
    return jnp.stack([first,second],axis=-1)


class Cache(NamedTuple):
    prefix_mask:object
    kv_cache:object
    language_delta:object
    position_delta:object


@dataclasses.dataclass(frozen=True)
class PositionBridgeConfig(LanguageBridgeCheckConfig):
    def create(self,rng):return PositionBridgePi0(self,rngs=nnx.Rngs(rng))

    def load(self,params,*,remove_extra_params=False):
        if remove_extra_params:raise BridgeWeightError('Refusing to drop trained bridge parameters')
        model=nnx.eval_shape(self.create,jax.random.key(0));graph,state=nnx.split(model)
        expected=flax.traverse_util.flatten_dict(state.to_pure_dict(),sep='/')
        loaded=flax.traverse_util.flatten_dict(params,sep='/')
        required={'language_position_bridge/kernel','language_condition_bridge/lang_ada_proj/kernel',
                  'language_condition_bridge/lang_ada_proj/bias'}
        if not required.issubset(expected) or set(loaded)!=set(expected):
            raise BridgeWeightError('Inference requires entire trained tree including all bridge projections')
        for key,value in loaded.items():
            ref=expected[key]
            if ref is None and value is None:continue
            if ref is None or value is None or isinstance(value,jax.ShapeDtypeStruct) or tuple(value.shape)!=tuple(ref.shape):
                raise BridgeWeightError('Missing/non-array/mismatched trained parameter: '+key)
            if value.dtype!=ref.dtype and not (jnp.issubdtype(value.dtype,jnp.floating) and jnp.issubdtype(ref.dtype,jnp.floating)):
                raise BridgeWeightError('Nonfloating trained dtype mismatch: '+key)
        state.replace_by_pure_dict(params)
        return nnx.merge(graph,state)


@dataclasses.dataclass(frozen=True)
class PositionWeightLoader:
    params_path:str
    def load(self,params):
        loaded=base.restore_params(download.maybe_download(self.params_path),restore_type=np.ndarray)
        if 'language_position_bridge' in loaded:raise BridgeWeightError('Fresh B0 cannot contain trained position bridge')
        reference=dict(params);position=reference.pop('language_position_bridge')
        merged,_=merge_language_bridge_params(loaded,reference,mode='base_init')
        merged['language_position_bridge']=position
        return merged


class PositionBridgePi0(private.Pi0):
    def __init__(self,config,*,rngs):
        super().__init__(config,rngs=rngs)
        self.insulate_language=config.insulate_language
        self.bridge_task_header=config.bridge_task_header;self.bridge_state_marker=config.bridge_state_marker
        width=self.PaliGemma.llm.module.configs[0].width;condition=self.action_in_proj.out_features
        self.language_condition_bridge=LanguageConditionBridge(width,condition,rngs=rngs)
        self.language_position_bridge=nnx.Linear(width,2*condition,use_bias=False,
            kernel_init=nnx.initializers.zeros,rngs=rngs)

    def _bridge_prepare(self,observation,preprocess_rng=None,train=False):
        observation=base.preprocess_observation(preprocess_rng,observation,train=train)
        span=native_instruction_mask(observation.tokenized_prompt,observation.tokenized_prompt_mask,
            self.bridge_task_header,self.bridge_state_marker)
        tokens,mask,ar=self.embed_prefix(observation)
        (hidden,_),kv=self.PaliGemma.llm([tokens,None],mask=original_pi0.make_attn_mask(mask,ar),positions=jnp.cumsum(mask,axis=1)-1)
        span=jnp.pad(span,((0,0),(tokens.shape[1]-span.shape[1],0)))
        zeros=jnp.zeros((tokens.shape[0],self.action_in_proj.out_features),jnp.float32)
        delta=self.language_condition_bridge(hidden,span,zeros,insulate_language=self.insulate_language)
        count=jnp.sum(span,axis=1,keepdims=True)
        pooled=jnp.sum(jnp.where(span[...,None],hidden.astype(jnp.float32),0.),axis=1)/jnp.maximum(count,1)
        if self.insulate_language:pooled=jax.lax.stop_gradient(pooled)
        coefficients=self.language_position_bridge(pooled).reshape(tokens.shape[0],2,-1)
        position=jnp.einsum('jr,brd->bjd',position_basis(self.action_horizon),coefficients)
        position=jnp.where((count>0)[...,None],position,0.)
        return observation,Cache(mask,kv,delta,position),tokens,ar

    def _position_velocity(self,observation,x,time,cache):
        time=jnp.broadcast_to(time,(x.shape[0],))
        suffix,mask,ar,time_condition=self.embed_suffix(observation,x,time)
        if suffix.shape[1]!=self.action_horizon:raise ValueError('Position bridge only conditions executable action tokens')
        condition=(time_condition+cache.language_delta.astype(time_condition.dtype))[:,None,:]+cache.position_delta.astype(time_condition.dtype)
        full=jnp.concatenate([jnp.broadcast_to(cache.prefix_mask[:,None,:],(x.shape[0],suffix.shape[1],cache.prefix_mask.shape[1])),
            original_pi0.make_attn_mask(mask,ar)],axis=-1)
        positions=jnp.sum(cache.prefix_mask,axis=-1)[:,None]+jnp.cumsum(mask,axis=1)-1
        (_,hidden),_=self.PaliGemma.llm([None,suffix],mask=full,positions=positions,kv_cache=cache.kv_cache,adarms_cond=[None,condition])
        return self.action_out_proj(hidden[:,-self.action_horizon:])

    def compute_loss_and_metrics(self,rng,observation,actions,*,train=False):
        prep,noise_rng,time_rng=jax.random.split(rng,3)
        observation,cache,tokens,ar=self._bridge_prepare(observation,prep,train)
        noise=jax.random.normal(noise_rng,actions.shape)
        time=jax.random.beta(time_rng,1.5,1,actions.shape[:-2])*.999+.001
        x=time[...,None,None]*noise+(1-time[...,None,None])*actions
        velocity=self._position_velocity(observation,x,time,cache)
        loss=jnp.mean((velocity-(noise-actions))**2,axis=-1)
        metrics=dict(fm_loss=jnp.mean(loss),bridge_delta_l2=jnp.mean(jnp.linalg.norm(cache.language_delta,axis=-1)),
            bridge_position_delta_l2=jnp.mean(jnp.linalg.norm(cache.position_delta,axis=-1)))
        if self.ck_queries and observation.ck_labels is not None:
            aux,ck=self._ck_loss(rng,observation,actions,cache.kv_cache,tokens,cache.prefix_mask,ar)
            loss=loss+aux[:,None];metrics.update(ck)
        return loss,metrics

    def predict_velocity(self,observation,noisy_actions,time):
        observation,cache,_,_=self._bridge_prepare(observation)
        return self._position_velocity(observation,noisy_actions,time,cache)

    def _bridge_denoise(self,observation,cache,noise,num_steps):
        dt=-1./num_steps
        def step(carry):
            x,t=carry
            return x+dt*self._position_velocity(observation,x,jnp.broadcast_to(t,(x.shape[0],)),cache),t+dt
        return jax.lax.while_loop(lambda c:c[1]>=-dt/2,step,(noise,1.))[0]

    sample_actions=LanguageBridgeCheckPi0.sample_actions
    flow_errors=LanguageBridgeCheckPi0.flow_errors

    def sample_and_check(self,observation,noise,*,num_steps=10):
        observation,cache,_,_=self._bridge_prepare(observation);b,n=noise.shape[:2]
        repeated=Cache(jnp.repeat(cache.prefix_mask,n,0),jax.tree.map(lambda x:jnp.repeat(x,n,1),cache.kv_cache),
            jnp.repeat(cache.language_delta,n,0),jnp.repeat(cache.position_delta,n,0))
        actions=self._bridge_denoise(None,repeated,noise.reshape(b*n,*noise.shape[2:]),num_steps)
        if not self.ck_queries:return actions.reshape(noise.shape),jnp.zeros((b,n,3),jnp.float32)
        checks=self._ck_predict(repeated.kv_cache,repeated.prefix_mask,actions)
        return actions.reshape(noise.shape),checks.reshape(b,n,3)


def add_position_bridge(config,*,base_init):
    changes=dict(model=PositionBridgeConfig(**dataclasses.asdict(config.model)))
    if base_init:changes['weight_loader']=PositionWeightLoader(config.weight_loader.params_path)
    return dataclasses.replace(config,**changes)
