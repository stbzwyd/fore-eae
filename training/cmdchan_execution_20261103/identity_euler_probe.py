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

def split_denoise(self,prefix_out,prefix_mask,kv_cache,noise,num_steps,*,barrier=False):
    dt=-1./num_steps
    batch_size=noise.shape[0]
    def step(carry):
        x_t,time=carry
        tokens,mask,ar,cond=self.embed_suffix(None,x_t,jnp.broadcast_to(time,batch_size))
        full=jnp.concatenate([einops.repeat(prefix_mask,'b p -> b s p',s=tokens.shape[1]),pi0.make_attn_mask(mask,ar)],axis=-1)
        positions=jnp.sum(prefix_mask,axis=-1)[:,None]+jnp.cumsum(mask,axis=-1)-1
        (_,suffix),_=self.PaliGemma.llm([None,tokens],mask=full,positions=positions,kv_cache=kv_cache,adarms_cond=[None,cond])
        hidden=suffix[:,-self.action_horizon:]
        base_velocity=self.action_out_proj(hidden)
        delta=self._delta(hidden,prefix_out,prefix_mask)
        next_base=x_t+dt*base_velocity
        if barrier: next_base=jax.lax.optimization_barrier(next_base)
        return next_base+dt*delta,time+dt
    return jax.lax.while_loop(lambda c:c[1]>=-dt/2,step,(noise,1.))[0]

def separated(self,*args,**kwargs):return split_denoise(self,*args,**kwargs,barrier=False)
def separated_barrier(self,*args,**kwargs):return split_denoise(self,*args,**kwargs,barrier=True)

def velocity_probe(self,observation,noise):
    _,prefix,mask,cache=self._prefix(observation)
    b,n=noise.shape[:2]
    cache=jax.tree.map(lambda x:jnp.repeat(x,n,axis=1),cache)
    mask=jnp.repeat(mask,n,axis=0);prefix=jnp.repeat(prefix,n,axis=0)
    x=noise.reshape(b*n,*noise.shape[2:])
    tokens,s_mask,ar,cond=self.embed_suffix(None,x,jnp.ones(b*n))
    full=jnp.concatenate([einops.repeat(mask,'b p -> b s p',s=tokens.shape[1]),pi0.make_attn_mask(s_mask,ar)],axis=-1)
    positions=jnp.sum(mask,axis=-1)[:,None]+jnp.cumsum(s_mask,axis=-1)-1
    (_,suffix),_=self.PaliGemma.llm([None,tokens],mask=full,positions=positions,kv_cache=cache,adarms_cond=[None,cond])
    hidden=suffix[:,-self.action_horizon:]
    return self.action_out_proj(hidden),self._delta(hidden,prefix,mask)

def detailed(a,b):
    data=compare(a,b)
    diff=np.asarray(a)!=np.asarray(b)
    places=np.argwhere(diff)
    data['executed14']=compare(a[...,:14],b[...,:14])
    data['padded18']=compare(a[...,14:],b[...,14:])
    data['first_difference']=(dict(index=places[0].tolist(),native=float(np.asarray(a)[tuple(places[0])]),candidate=float(np.asarray(b)[tuple(places[0])])) if len(places) else None)
    return data

native_fn=nnx_utils.module_jit(base.sample_and_check)
a_n,c_n=native_fn(native_obs,noise)
v,d=nnx_utils.module_jit(types.MethodType(velocity_probe,cc))(obs,noise)
report['velocity_probe']=dict(v_base_dtype=str(v.dtype),delta_dtype=str(d.dtype),delta_max_abs=float(jnp.max(jnp.abs(d))),v_base_max_abs=float(jnp.max(jnp.abs(v))))
report['variants']={}
original=type(cc)._denoise_cc
for label,method in [('original_combined',original),('separate_updates',separated),('separate_updates_barrier',separated_barrier)]:
    type(cc)._denoise_cc=method
    a_c,c_c=nnx_utils.module_jit(cc.sample_and_check)(obs,noise)
    report['variants'][label]=dict(action=detailed(a_n,a_c),check=compare(c_n,c_c))
    report['variants'][label]['identity']=report['variants'][label]['action']['equal'] and report['variants'][label]['check']['equal']
    report['status']='RUNNING';write()
type(cc)._denoise_cc=original
report['status']='COMPLETE';write()
