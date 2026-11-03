"""Repair only the identity-test reference: real FM42 check config, unchanged models."""
import dataclasses
import json
import os
from pathlib import Path
import sys
import time
import types
import einops

HERE=Path('/data/yandong.wang/workspace/fore/v2/runs/20261020_eae/training/cmdchan_20261103')
sys.path=[p for p in sys.path if Path(p or '.').resolve()!=Path(__file__).resolve().parent]
sys.path.insert(0,str(HERE))
import smoke_cmdchan as smoke
import flax.nnx as nnx
import jax
import jax.numpy as jnp
import numpy as np
from openpi.models import model as base_model, pi0_config, pi0
from openpi.shared import nnx_utils

ROOT=HERE.parents[1]
SHARED=Path('/data/yandong_claude_xfer/fore_eae')
out=Path(sys.argv[1]);started=time.time()
report={}

def write():
    report['seconds']=time.time()-started
    tmp=out.with_suffix('.pending.json');tmp.write_text(json.dumps(report,indent=2)+'\n');tmp.replace(out)
    print(json.dumps(report,indent=2),flush=True)

def compare(a,b):
    return dict(equal=bool(np.array_equal(a,b)),max_abs_diff=float(jnp.max(jnp.abs(a-b))),mean_abs_diff=float(jnp.mean(jnp.abs(a-b))))

old_native,config,raw,ds=smoke.pipeline(SHARED/'training/cf_demos/dev8_ep0_29_plus_motion_20261026',base_init=False)
base_cfg=pi0_config.Pi0Config(**{f.name:getattr(config.model,f.name) for f in dataclasses.fields(pi0_config.Pi0Config)})
report['reference_correction']={'old_ck_queries':old_native.model.ck_queries,'correct_ck_queries':base_cfg.ck_queries,
    'old_counterfactual_prompt':old_native.model.ck_counterfactual_prompt,'correct_counterfactual_prompt':base_cfg.ck_counterfactual_prompt,
    'correct_config':repr(base_cfg),'model_source_modified':False,'checkpoint':str(ROOT/'checkpoints/pi05_aloha_full_base/motiona100_20261027_v2_push_s42/5000/params')}
assert base_cfg.ck_queries==4 and config.model.ck_queries==4
params=base_model.restore_params(report['reference_correction']['checkpoint'],restore_type=np.ndarray)
base=base_cfg.load(params,remove_extra_params=False)
prefix_cfg,action_cfg=base.PaliGemma.llm.module.configs
m=config.model
channel=smoke.cm.CommandChannel(action_cfg.width,prefix_cfg.width,m.action_dim,m.action_horizon,m.cc_width,m.cc_depth,m.cc_heads,rngs=nnx.Rngs(0))
cc=m.load(dict(params,cmdchan=nnx.state(channel).to_pure_dict()),remove_extra_params=False)
item=ds[len(raw._base)];item.pop('actions')
obs=base_model.Observation.from_dict(jax.tree.map(lambda z:jnp.asarray(z)[None],item))
native_obs=smoke.cm.native(obs)
noise=jax.random.normal(jax.random.key(7),(1,2,m.action_horizon,m.action_dim))


def detailed(a,b):
    data=compare(a,b)
    data['executed14']=compare(a[...,:14],b[...,:14])
    data['padded18']=compare(a[...,14:],b[...,14:])
    places=np.argwhere(np.asarray(a)!=np.asarray(b))
    data['first_difference']=(dict(index=places[0].tolist(),native=float(np.asarray(a)[tuple(places[0])]),candidate=float(np.asarray(b)[tuple(places[0])])) if len(places) else None)
    return data

# Compute common prefix/cache exactly once, then feed both models identical arrays.
_,prefix,mask,cache=nnx_utils.module_jit(cc._prefix)(obs)
b,n=noise.shape[:2]
cache=jax.tree.map(lambda x:jnp.repeat(x,n,axis=1),cache)
mask=jnp.repeat(mask,n,axis=0);prefix=jnp.repeat(prefix,n,axis=0)
x=noise.reshape(b*n,*noise.shape[2:])

def one_hidden(self,mask,cache,x):
    tokens,s_mask,ar,cond=self.embed_suffix(None,x,jnp.ones(x.shape[0]))
    full=jnp.concatenate([einops.repeat(mask,'b p -> b s p',s=tokens.shape[1]),pi0.make_attn_mask(s_mask,ar)],axis=-1)
    positions=jnp.sum(mask,axis=-1)[:,None]+jnp.cumsum(s_mask,axis=-1)-1
    (_,suffix),_=self.PaliGemma.llm([None,tokens],mask=full,positions=positions,kv_cache=cache,adarms_cond=[None,cond])
    return suffix[:,-self.action_horizon:]

def native_hidden_v(self,mask,cache,x):
    h=one_hidden(self,mask,cache,x)
    return h,self.action_out_proj(h)

def channel_hidden_v_delta(self,prefix,mask,cache,x):
    h=one_hidden(self,mask,cache,x)
    return h,self.action_out_proj(h),self._delta(h,prefix,mask)

def native_v_only(self,mask,cache,x):
    return self.action_out_proj(one_hidden(self,mask,cache,x))

def channel_combined(self,prefix,mask,cache,x):
    h=one_hidden(self,mask,cache,x)
    return self.action_out_proj(h)+self._delta(h,prefix,mask)

hn,vn=nnx_utils.module_jit(types.MethodType(native_hidden_v,base))(mask,cache,x)
hc,vc,dc=nnx_utils.module_jit(types.MethodType(channel_hidden_v_delta,cc))(prefix,mask,cache,x)
v_only=nnx_utils.module_jit(types.MethodType(native_v_only,base))(mask,cache,x)
v_comb=nnx_utils.module_jit(types.MethodType(channel_combined,cc))(prefix,mask,cache,x)
report['single_step']=dict(hidden=compare(hn,hc),base_velocity=detailed(vn,vc),
    native_extra_return_consumer=detailed(v_only,vn),native_vs_channel_combined=detailed(v_only,v_comb),
    hidden_dtype=str(hn.dtype),v_base_dtype=str(vn.dtype),delta_dtype=str(dc.dtype),delta_max_abs=float(jnp.max(jnp.abs(dc))))
report['status']='RUNNING';write()

an,cn=nnx_utils.module_jit(base.sample_and_check)(native_obs,noise)
ac,ccheck=nnx_utils.module_jit(cc.sample_and_check)(obs,noise)
report['real_channel']=dict(action=detailed(an,ac),check=compare(cn,ccheck))
old_delta=type(cc)._delta

def zeros_delta(self,hidden,prefix,mask):
    return jnp.zeros((*hidden.shape[:-1],self.action_dim),jnp.float32)

type(cc)._delta=zeros_delta
az,cz=nnx_utils.module_jit(cc.sample_and_check)(obs,noise)
type(cc)._delta=old_delta
report['zero_stub_diagnostic_only']=dict(action=detailed(an,az),check=compare(cn,cz),
    note='This disables the real channel only to locate consumer effects; it is not a proposed training or inference fix.')
report['status']='COMPLETE';write()
