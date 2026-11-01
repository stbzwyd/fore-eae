"""NEW span-required Pi05 computation/config and strict bridge weight loader.

No legacy model/loader/server is patched. This remains a model core: a new data
adapter must supply instruction span masks, and a new server must instantiate
this exact model. Legacy calls without a span fail explicitly.
"""
from __future__ import annotations
import dataclasses
import logging
import re
from typing import NamedTuple

import flax.nnx as nnx
import flax.traverse_util
import jax
import jax.numpy as jnp
import numpy as np

from openpi.models import model as base_model
from openpi.models import pi0 as legacy_pi0
from openpi.models.pi0_config import Pi0Config
from openpi.shared import download
try:
    from .language_condition_bridge import LanguageConditionBridge
except ImportError:
    from language_condition_bridge import LanguageConditionBridge


class SpanRequiredError(ValueError):pass
class UnsupportedBridgeCombination(ValueError):pass
class BridgeWeightError(ValueError):pass


@dataclasses.dataclass(frozen=True)
class LanguageConditionConfig(Pi0Config):
    pi05:bool=True
    insulate_language:bool=True

    def __post_init__(self):
        super().__post_init__()
        if not self.pi05:raise UnsupportedBridgeCombination('Language bridge currently supports Pi05 only')
        if self.fs_offsets or self.ck_queries or self.ck_pc_w or self.ck_lora_rank:
            raise UnsupportedBridgeCombination('New bridge core does not support fs/check/PCC/ck-LoRA combinations')

    def create(self,rng):return LanguageConditionPi0(self,rngs=nnx.Rngs(rng))

    def load(self,params,*,remove_extra_params=False):
        """Strict inference restore; never use BaseModelConfig's tree intersection."""
        if remove_extra_params:
            raise BridgeWeightError('Bridge restore refuses silent parameter removal')
        model=nnx.eval_shape(self.create,jax.random.key(0))
        graph,state=nnx.split(model)
        merged,report=merge_language_bridge_params(params,state.to_pure_dict(),mode='trained_bridge')
        if any(isinstance(value,jax.ShapeDtypeStruct) for value in jax.tree.leaves(merged)):
            raise BridgeWeightError('Inference restore requires actual arrays for every parameter; missing training-only allowances cannot remain abstract')
        logging.info('Strict language-bridge inference restore: %s',report)
        state.replace_by_pure_dict(merged)
        return nnx.merge(graph,state)

    def load_pytorch(self,*args,**kwargs):
        raise UnsupportedBridgeCombination('No PyTorch bridge model is implemented; refusing legacy PyTorch fallback')


class PrefixLanguageCache(NamedTuple):
    prefix_mask:jax.Array
    kv_cache:object
    language_delta:jax.Array


def _require_span(model,observation,language_span_mask):
    if language_span_mask is None:raise SpanRequiredError('Explicit instruction language_span_mask is required; no legacy fallback')
    for field in ('fs_target','fs_valid','ck_labels','ck_other_actions','ck_cf_tokenized_prompt','ck_cf_tokenized_prompt_mask'):
        if getattr(observation,field,None) is not None:raise UnsupportedBridgeCombination('Unsupported action auxiliary field: '+field)
    ids=getattr(observation,'tokenized_prompt',None);valid=getattr(observation,'tokenized_prompt_mask',None)
    if ids is None or valid is None:raise SpanRequiredError('Existing tokenized prompt and mask are required')
    mask=jnp.asarray(language_span_mask,dtype=jnp.bool_)
    if ids.ndim!=2 or valid.shape!=ids.shape or mask.shape!=ids.shape:
        raise SpanRequiredError('Span must be text-token mask[B,L], aligned to the unchanged original token IDs')
    return mask & valid


def prepare_language_prefix(model,observation,*,language_span_mask=None,preprocess_rng=None,train=False):
    """Prefill once; preserve KV dtype and retain only the small bridge delta."""
    text_span=_require_span(model,observation,language_span_mask)
    if train and preprocess_rng is None:raise ValueError('Train preprocessing requires an explicit RNG')
    observation=model._language_preprocess(observation,preprocess_rng,train)
    prefix_tokens,prefix_mask,prefix_ar_mask=model.embed_prefix(observation)
    if prefix_tokens.shape[1]<text_span.shape[1]:raise SpanRequiredError('Prefix is shorter than its text tokens')
    positions=jnp.cumsum(prefix_mask,axis=1)-1
    (prefix_hidden,_),kv_cache=model.PaliGemma.llm([prefix_tokens,None],
        mask=legacy_pi0.make_attn_mask(prefix_mask,prefix_ar_mask),positions=positions)
    full_span=jnp.pad(text_span,((0,0),(prefix_tokens.shape[1]-text_span.shape[1],0)))
    # Time MLP conditions are constructed later. This float32 zero is used only
    # to cache the projection, which is cast to each original condition dtype.
    zeros=jnp.zeros((prefix_tokens.shape[0],model.language_condition_bridge.condition_width),jnp.float32)
    delta=model.language_condition_bridge(prefix_hidden,full_span,zeros,
        insulate_language=model.insulate_language)
    return observation,PrefixLanguageCache(prefix_mask,kv_cache,delta)


def velocity_from_language_cache(model,observation,noisy_actions,timestep,cache):
    """Suffix-only forward using the same old attention mask/position contract."""
    if noisy_actions.ndim!=3 or noisy_actions.shape[1:]!=(model.action_horizon,model.action_dim):raise ValueError('Noisy action shape differs from model horizon/dim')
    if noisy_actions.shape[0]!=cache.prefix_mask.shape[0]:raise ValueError('Prefix/action batch mismatch')
    timestep=jnp.broadcast_to(timestep,(noisy_actions.shape[0],))
    suffix_tokens,suffix_mask,suffix_ar_mask,time_condition=model.embed_suffix(observation,noisy_actions,timestep)
    if time_condition is None:raise UnsupportedBridgeCombination('Original Pi05 adaRMS condition is missing')
    condition=time_condition+cache.language_delta.astype(time_condition.dtype)
    suffix_attention=legacy_pi0.make_attn_mask(suffix_mask,suffix_ar_mask)
    prefix_attention=jnp.broadcast_to(cache.prefix_mask[:,None,:],(noisy_actions.shape[0],suffix_tokens.shape[1],cache.prefix_mask.shape[1]))
    full_attention=jnp.concatenate([prefix_attention,suffix_attention],axis=-1)
    positions=jnp.sum(cache.prefix_mask,axis=-1)[:,None]+jnp.cumsum(suffix_mask,axis=-1)-1
    (prefix_out,suffix_out),_=model.PaliGemma.llm([None,suffix_tokens],
        mask=full_attention,positions=positions,kv_cache=cache.kv_cache,adarms_cond=[None,condition])
    if prefix_out is not None:raise RuntimeError('Suffix-only forward unexpectedly returned prefix output')
    return model.action_out_proj(suffix_out[:,-model.action_horizon:])


def predict_velocity_with_span(model,observation,noisy_actions,timestep,*,language_span_mask=None,preprocess_rng=None,train=False):
    observation,cache=prepare_language_prefix(model,observation,language_span_mask=language_span_mask,preprocess_rng=preprocess_rng,train=train)
    return velocity_from_language_cache(model,observation,noisy_actions,timestep,cache)


def sample_actions_with_span(model,rng,observation,*,language_span_mask=None,num_steps=10,noise=None):
    if not isinstance(num_steps,int) or num_steps<1:raise ValueError('num_steps must be a positive static Python integer')
    observation,cache=prepare_language_prefix(model,observation,language_span_mask=language_span_mask,train=False)
    batch_size=observation.state.shape[0]
    if noise is None:noise=jax.random.normal(rng,(batch_size,model.action_horizon,model.action_dim))
    if noise.shape!=(batch_size,model.action_horizon,model.action_dim):raise ValueError('Sampling noise shape differs')
    dt=-1.0/num_steps
    def step(carry):
        x_t,time=carry
        v_t=velocity_from_language_cache(model,observation,x_t,jnp.broadcast_to(time,batch_size),cache)
        return x_t+dt*v_t,time+dt
    def cond(carry):return carry[1]>=-dt/2
    return jax.lax.while_loop(cond,step,(noise,1.0))[0]


class LanguageConditionPi0(legacy_pi0.Pi0):
    """Real Pi0 subclass; requires NEW dataset/server span-aware adapters."""
    def __init__(self,config:LanguageConditionConfig,*,rngs:nnx.Rngs):
        if not isinstance(config,LanguageConditionConfig):raise TypeError('Use the explicit LanguageConditionConfig')
        super().__init__(config,rngs=rngs)
        self.insulate_language=config.insulate_language
        self.language_condition_bridge=LanguageConditionBridge(
            self.PaliGemma.llm.module.configs[0].width,self.action_in_proj.out_features,rngs=rngs)

    def _language_preprocess(self,observation,rng,train):
        return base_model.preprocess_observation(rng,observation,train=train)

    def predict_velocity(self,observation,noisy_actions,timestep,*,language_span_mask=None,preprocess_rng=None,train=False):
        return predict_velocity_with_span(self,observation,noisy_actions,timestep,language_span_mask=language_span_mask,preprocess_rng=preprocess_rng,train=train)

    def sample_actions(self,rng,observation,*,language_span_mask=None,num_steps=10,noise=None):
        return sample_actions_with_span(self,rng,observation,language_span_mask=language_span_mask,num_steps=num_steps,noise=noise)

    def compute_loss_and_metrics(self,*args,**kwargs):
        raise SpanRequiredError('Legacy training API has no instruction span. Use compute_loss_with_language_span and a NEW trainer adapter')

    def _denoise(self,*args,**kwargs):
        raise SpanRequiredError('Legacy prefix-only cache has no language delta; use span-aware sample_actions')

    def flow_errors(self,*args,**kwargs):
        raise SpanRequiredError('Legacy flow_errors ignores the bridge; use explicit-span predict_velocity and compute the desired error')

    def predict_effects(self,*args,**kwargs):
        raise UnsupportedBridgeCombination('Foresight inference is unsupported by this bridge-only variant')

    def check_chunks(self,*args,**kwargs):
        raise UnsupportedBridgeCombination('Check inference is unsupported by this bridge-only variant')

    def sample_and_check(self,*args,**kwargs):
        raise UnsupportedBridgeCombination('Check inference is unsupported by this bridge-only variant')

    def compute_loss_with_language_span(self,rng,observation,actions,*,language_span_mask=None,train=False):
        preprocess_rng,noise_rng,time_rng=jax.random.split(rng,3)
        observation,cache=prepare_language_prefix(self,observation,language_span_mask=language_span_mask,preprocess_rng=preprocess_rng,train=train)
        noise=jax.random.normal(noise_rng,actions.shape)
        time=jax.random.beta(time_rng,1.5,1,actions.shape[:-2])*.999+.001
        x_t=time[...,None,None]*noise+(1-time[...,None,None])*actions
        prediction=velocity_from_language_cache(self,observation,x_t,time,cache)
        loss=jnp.mean(jnp.square(prediction-(noise-actions)),axis=-1)
        return loss,dict(fm_loss=jnp.mean(loss),language_delta_l2=jnp.mean(jnp.linalg.norm(cache.language_delta,axis=-1)))


BRIDGE_KEYS=frozenset(('language_condition_bridge/lang_ada_proj/kernel','language_condition_bridge/lang_ada_proj/bias'))
OLD_ALLOWED_MISSING=re.compile(r'.*lora.*|fs_.*|ck_.*')


def merge_language_bridge_params(loaded,reference,*,mode='trained_bridge'):
    """Strict full-tree merge, with explicit base-init vs trained-restore modes.

    Base init may retain exactly the two zero-initialized bridge parameters and
    the old LoRA/fs/ck allowances. A trained bridge restore must contain both
    bridge parameters; it never silently replaces them with zeros. Reference
    must itself describe the new bridge model, preventing use with old Pi0.
    """
    if mode not in ('base_init','trained_bridge'):raise BridgeWeightError('Unknown bridge checkpoint mode')
    flat_ref=flax.traverse_util.flatten_dict(reference,sep='/');flat_loaded=flax.traverse_util.flatten_dict(loaded,sep='/')
    if not BRIDGE_KEYS.issubset(flat_ref):raise BridgeWeightError('Reference is not a span-aware bridge model; refusing to drop bridge weights')
    bridge_loaded=BRIDGE_KEYS & flat_loaded.keys()
    if mode=='base_init' and bridge_loaded:raise BridgeWeightError('base_init cannot silently reuse a trained bridge')
    if mode=='trained_bridge' and bridge_loaded!=BRIDGE_KEYS:raise BridgeWeightError('Trained checkpoint is missing bridge parameters')
    extras=set(flat_loaded)-set(flat_ref)
    allowed_extras={k for k in extras if mode=='base_init' and OLD_ALLOWED_MISSING.fullmatch(k)}
    if extras-allowed_extras:raise BridgeWeightError('Unexpected checkpoint keys: '+repr(sorted(extras-allowed_extras)))
    merged={};missing=[];casts=[]
    for key,ref in flat_ref.items():
        if key not in flat_loaded:
            allow=OLD_ALLOWED_MISSING.fullmatch(key) or (mode=='base_init' and key in BRIDGE_KEYS)
            if not allow:raise BridgeWeightError('Missing non-whitelisted parameter: '+key)
            if key in BRIDGE_KEYS and not isinstance(ref,jax.ShapeDtypeStruct) and np.any(np.asarray(ref)!=0):raise BridgeWeightError('Base-init bridge reference must be zero initialized')
            merged[key]=ref;missing.append(key);continue
        value=flat_loaded[key]
        if tuple(value.shape)!=tuple(ref.shape):raise BridgeWeightError('Parameter shape differs: '+key)
        if np.dtype(value.dtype)!=np.dtype(ref.dtype):
            if not (jnp.issubdtype(value.dtype,jnp.floating) and jnp.issubdtype(ref.dtype,jnp.floating)):
                raise BridgeWeightError('Non-floating parameter dtype mismatch: '+key)
            value=value.astype(ref.dtype);casts.append(key)
        merged[key]=value
    if set(merged)!=set(flat_ref):raise BridgeWeightError('Merged parameter tree is incomplete')
    for key,ref in flat_ref.items():
        if tuple(merged[key].shape)!=tuple(ref.shape) or np.dtype(merged[key].dtype)!=np.dtype(ref.dtype):raise BridgeWeightError('Final shape/dtype check failed: '+key)
    return flax.traverse_util.unflatten_dict(merged,sep='/'),dict(mode=mode,initialized_missing=sorted(missing),explicit_dtype_casts=sorted(casts),ignored_old_auxiliary_keys=sorted(allowed_extras),full_tree_shape_dtype_verified=True)


@dataclasses.dataclass(frozen=True)
class LanguageBridgeWeightLoader:
    params_path:str
    mode:str='trained_bridge'
    def load(self,params):
        loaded=base_model.restore_params(download.maybe_download(self.params_path),restore_type=np.ndarray)
        merged,report=merge_language_bridge_params(loaded,params,mode=self.mode)
        logging.info('Strict language-bridge weight merge: %s',report)
        return merged
