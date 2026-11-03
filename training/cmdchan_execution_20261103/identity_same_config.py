"""Repair only the identity-test reference: real FM42 check config, unchanged models."""
import dataclasses
import json
import os
from pathlib import Path
import sys
import time
import types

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
native_fn=nnx_utils.module_jit(base.sample_and_check)
a_n,c_n=native_fn(native_obs,noise)
a_c,c_c=nnx_utils.module_jit(cc.sample_and_check)(obs,noise)
report.update(status='COMPLETE',action=compare(a_n,a_c),check=compare(c_n,c_c),channel_params=sum(int(np.prod(v.shape)) for v in jax.tree.leaves(nnx.state(channel,nnx.Param))),device=str(jax.devices()[0]))
report['identity']=report['action']['equal'] and report['check']['equal'];write()

if not report['identity']:
    a_n2,c_n2=native_fn(native_obs,noise)
    report['native_repeat_action']=compare(a_n,a_n2);report['native_repeat_check']=compare(c_n,c_n2)
    def native_prefix(model,observation):
        observation=base_model.preprocess_observation(None,observation,train=False)
        tok,mask,ar=model.embed_prefix(observation)
        _,cache=model.PaliGemma.llm([tok,None],mask=pi0.make_attn_mask(mask,ar),positions=jnp.cumsum(mask,axis=1)-1)
        return mask,cache
    mask_n,kv_n=nnx_utils.module_jit(types.MethodType(native_prefix,base))(native_obs)
    _,prefix_c,mask_c,kv_c=nnx_utils.module_jit(cc._prefix)(obs)
    leaves=[compare(x,y) for x,y in zip(jax.tree.leaves(kv_n),jax.tree.leaves(kv_c),strict=True)]
    report['prefix_kv']={'equal':all(x['equal'] for x in leaves),'max_abs_diff':max(x['max_abs_diff'] for x in leaves),'leaves':leaves,'mask_equal':bool(np.array_equal(mask_n,mask_c))}
    write()
