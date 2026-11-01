"""Trainable Pi05 language->adaRMS bridge retaining the original check recipe.

The unchanged native Pi05 Task/State token template supplies the span in both
training and inference. Observation, captions, check losses and server payloads
are unchanged. Only the policy's velocity condition gains a zero-init residual.
"""
from __future__ import annotations
import dataclasses

import flax.nnx as nnx
import flax.traverse_util
import jax
import jax.numpy as jnp

from openpi.models import model as base_model
from openpi.models import pi0
from openpi.models.pi0_config import Pi0Config
from language_condition_bridge import LanguageConditionBridge
from language_condition_model import (
    BRIDGE_KEYS, BridgeWeightError, LanguageBridgeWeightLoader, PrefixLanguageCache,
    velocity_from_language_cache,
)


def native_instruction_mask(ids, valid, header=(2,7071,235292), marker=(235269,3040,235292)):
    """Native tokenizer's BOS Task: ... , State: token span, excluding template.

    IDs are from the existing paligemma_tokenizer.model, not a new tokenizer.
    A truncated prompt with no State delimiter retains its valid language tail.
    A malformed/missing Task header yields an empty bridge contribution.
    """
    ids=jnp.asarray(ids);valid=jnp.asarray(valid,dtype=bool)
    if ids.ndim!=2 or ids.shape!=valid.shape or ids.shape[1]<max(len(header),len(marker)):
        raise ValueError('Expected native Pi05 prompt IDs/mask[B,L]')
    length=ids.shape[1]; n=length-len(marker)+1
    matches=jnp.ones((ids.shape[0],n),bool)
    for i,token in enumerate(marker):
        matches=matches & (ids[:,i:i+n]==token) & valid[:,i:i+n]
    # State is appended after the instruction; choose the final valid delimiter.
    end=jnp.max(jnp.where(matches,jnp.arange(n)[None,:],-1),axis=1)
    end=jnp.where(end>=len(header),end,length)
    start_ok=jnp.all(ids[:,:len(header)]==jnp.asarray(header),axis=1)
    positions=jnp.arange(length)[None,:]
    return valid & start_ok[:,None] & (positions>=len(header)) & (positions<end[:,None])


@dataclasses.dataclass(frozen=True)
class LanguageBridgeCheckConfig(Pi0Config):
    pi05:bool=True
    insulate_language:bool=True
    bridge_task_header:tuple[int,...]=(2,7071,235292)
    bridge_state_marker:tuple[int,...]=(235269,3040,235292)

    def __post_init__(self):
        super().__post_init__()
        if not self.pi05 or self.fs_offsets or self.ck_pc_w or self.ck_lora_rank:
            raise ValueError('This bridge supports native Pi05 with ordinary check auxiliaries only')

    def create(self,rng):
        return LanguageBridgeCheckPi0(self,rngs=nnx.Rngs(rng))

    def load(self,params,*,remove_extra_params=False):
        # Preserve the original serving loader's BF16 parameter dtype. The
        # earlier bridge prototype cast back to shape-init FP32; that would
        # change the baseline serving path even with a zero bridge.
        if remove_extra_params:raise BridgeWeightError('Refusing to drop trained bridge parameters')
        model=nnx.eval_shape(self.create,jax.random.key(0));graph,state=nnx.split(model)
        expected=flax.traverse_util.flatten_dict(state.to_pure_dict(),sep='/')
        loaded=flax.traverse_util.flatten_dict(params,sep='/')
        if not BRIDGE_KEYS.issubset(expected) or set(loaded)!=set(expected):
            raise BridgeWeightError('Inference needs the entire trained tree including both bridge parameters')
        for key,value in loaded.items():
            ref=expected[key]
            if isinstance(value,jax.ShapeDtypeStruct) or tuple(value.shape)!=tuple(ref.shape):
                raise BridgeWeightError('Missing/non-array or mismatched trained parameter: '+key)
            if value.dtype!=ref.dtype and not (jnp.issubdtype(value.dtype,jnp.floating) and jnp.issubdtype(ref.dtype,jnp.floating)):
                raise BridgeWeightError('Nonfloating parameter dtype mismatch: '+key)
        state.replace_by_pure_dict(params)
        return nnx.merge(graph,state)

    def load_pytorch(self,*args,**kwargs):
        raise ValueError('No PyTorch implementation exists for this bridge')


class LanguageBridgeCheckPi0(pi0.Pi0):
    def __init__(self,config,*,rngs):
        super().__init__(config,rngs=rngs)
        self.insulate_language=config.insulate_language
        self.bridge_task_header=config.bridge_task_header
        self.bridge_state_marker=config.bridge_state_marker
        self.language_condition_bridge=LanguageConditionBridge(
            self.PaliGemma.llm.module.configs[0].width,self.action_in_proj.out_features,rngs=rngs)

    def _bridge_preprocess(self,observation,rng,train):
        return base_model.preprocess_observation(rng,observation,train=train)

    def _bridge_prepare(self,observation,preprocess_rng=None,train=False):
        observation=self._bridge_preprocess(observation,preprocess_rng,train)
        span=native_instruction_mask(observation.tokenized_prompt,observation.tokenized_prompt_mask,
            self.bridge_task_header,self.bridge_state_marker)
        tokens,mask,ar=self.embed_prefix(observation)
        (hidden,_),kv=self.PaliGemma.llm([tokens,None],mask=pi0.make_attn_mask(mask,ar),positions=jnp.cumsum(mask,axis=1)-1)
        span=jnp.pad(span,((0,0),(tokens.shape[1]-span.shape[1],0)))
        zeros=jnp.zeros((tokens.shape[0],self.language_condition_bridge.condition_width),jnp.float32)
        delta=self.language_condition_bridge(hidden,span,zeros,insulate_language=self.insulate_language)
        return observation,PrefixLanguageCache(mask,kv,delta),tokens,ar

    def compute_loss_and_metrics(self,rng,observation,actions,*,train=False):
        preprocess_rng,noise_rng,time_rng=jax.random.split(rng,3)
        observation,cache,prefix_tokens,prefix_ar=self._bridge_prepare(observation,preprocess_rng,train)
        noise=jax.random.normal(noise_rng,actions.shape)
        time=jax.random.beta(time_rng,1.5,1,actions.shape[:-2])*.999+.001
        x=time[...,None,None]*noise+(1-time[...,None,None])*actions
        velocity=velocity_from_language_cache(self,observation,x,time,cache)
        loss=jnp.mean(jnp.square(velocity-(noise-actions)),axis=-1)
        metrics={'fm_loss':jnp.mean(loss),'bridge_delta_l2':jnp.mean(jnp.linalg.norm(cache.language_delta,axis=-1))}
        if self.ck_queries and observation.ck_labels is not None:
            aux,ck_metrics=self._ck_loss(rng,observation,actions,cache.kv_cache,prefix_tokens,cache.prefix_mask,prefix_ar)
            loss=loss+aux[:,None];metrics=metrics|ck_metrics
        return loss,metrics

    def predict_velocity(self,observation,noisy_actions,time):
        observation,cache,_,_=self._bridge_prepare(observation)
        return velocity_from_language_cache(self,observation,noisy_actions,time,cache)

    def _bridge_denoise(self,observation,cache,noise,num_steps):
        dt=-1.0/num_steps
        def step(carry):
            x,t=carry
            v=velocity_from_language_cache(self,observation,x,jnp.broadcast_to(t,(x.shape[0],)),cache)
            return x+dt*v,t+dt
        return jax.lax.while_loop(lambda carry:carry[1]>=-dt/2,step,(noise,1.0))[0]

    def sample_actions(self,rng,observation,*,num_steps=10,noise=None):
        observation,cache,_,_=self._bridge_prepare(observation)
        if noise is None:
            noise=jax.random.normal(rng,(observation.state.shape[0],self.action_horizon,self.action_dim))
        return self._bridge_denoise(observation,cache,noise,num_steps)

    def sample_and_check(self,observation,noise,*,num_steps=10):
        observation,cache,_,_=self._bridge_prepare(observation)
        b,n=noise.shape[:2]
        repeated=PrefixLanguageCache(jnp.repeat(cache.prefix_mask,n,axis=0),
            jax.tree.map(lambda x:jnp.repeat(x,n,axis=1),cache.kv_cache),jnp.repeat(cache.language_delta,n,axis=0))
        actions=self._bridge_denoise(None,repeated,noise.reshape(b*n,*noise.shape[2:]),num_steps)
        if not self.ck_queries:
            return actions.reshape(noise.shape),jnp.zeros((b,n,3),jnp.float32)
        check=self._ck_predict(repeated.kv_cache,repeated.prefix_mask,actions)
        return actions.reshape(noise.shape),check.reshape(b,n,3)

    def flow_errors(self,observation,actions,noise,time,dims=None):
        x=time[:,None,None]*noise+(1-time[:,None,None])*actions
        velocity=self.predict_velocity(observation,x,time)
        return pi0._mean_flow_error(velocity,noise-actions,dims)


def add_bridge_to_train_config(config,*,base_init):
    """Same base recipe/data/check fields; only the model class and two params change."""
    model=LanguageBridgeCheckConfig(**dataclasses.asdict(config.model))
    changes={'model':model}
    if base_init:
        changes['weight_loader']=LanguageBridgeWeightLoader(config.weight_loader.params_path,mode='base_init')
    return dataclasses.replace(config,**changes)
