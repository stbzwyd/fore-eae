"""Frozen model forward pass only; no policy gradients, actions or weight updates."""
from diag_common import *
import argparse,sys,types,hashlib
import numpy as np

def sketch(x,d,seed=1711):
 a=np.asarray(x,np.float32).reshape(-1);rng=np.random.default_rng(seed);b=rng.integers(0,d,len(a));sign=rng.integers(0,2,len(a))*2-1
 return np.bincount(b,weights=a*sign,minlength=d).astype(np.float32)

def main(model,smoke=False):
 panel=read(OLD/'PANEL.json');d=panel['models'][model]
 sys.path.insert(0,str(E/'training'));import eae_config
 sys.path.insert(0,str(E/'training/scaleup_20261104'));import serve_scale
 serve_scale.install(d['interface'])
 _,cfg=eae_config.build_config(variant='check',exp_name='interface_linear_probe')
 from openpi.policies import policy_config
 from openpi.models import model as model_lib,pi0
 from openpi.shared import nnx_utils
 from craft_model_20261031 import preprocess
 import jax,jax.numpy as jnp
 sys.path.insert(0,str(E/'eval'));from eae_serve import raw_observation
 policy=policy_config.create_trained_policy(cfg,Path(d['checkpoint']),sample_kwargs={'num_steps':10})
 def features(self,obs):
  obs=preprocess(obs,jax.random.key(0),False)
  if model=='expanded_bn':
   _,_,skill=self._query_kv(obs,self.craft_skill.value,return_hidden=True)
   _,_,state=self._query_kv(obs,self.craft_state.value,text=False,return_hidden=True)
   state=state[:,-32:];skill=skill[:,-32:]
   return dict(bn_state32=state,bn_skill32=skill,bn_all64=jnp.concatenate([state,skill],axis=1))
  tokens,mask,ar=self.embed_prefix(obs)
  (hidden,_),_=self.PaliGemma.llm([tokens,None],mask=pi0.make_attn_mask(mask,ar),positions=jnp.cumsum(mask,axis=1)-1)
  return dict(plain_prefix=hidden*mask[:,:,None])
 forward=nnx_utils.module_jit(types.MethodType(features,policy._model))
 out=W/('smoke_features' if smoke else 'features')/model;out.mkdir(parents=True,exist_ok=True);count=0;missing=[]
 for task in (TASKS[:1] if smoke else TASKS):
  for ep in range(1 if smoke else 30):
   root=W/'inputs'/task/f'episode{ep:03d}';dest=out/f'{task}__{ep:03d}.npz'
   if dest.exists():count+=3;continue
   if not (root/'READY.json').exists():missing.append(str(root));continue
   z=np.load(root/'observations.npz');meta=read(root/'READY.json');rows={}
   for i in range(3):
    inputs=policy._input_transform(raw_observation([z[c][i] for c in ['head','left','right']],z['state'][i],meta['language']))
    obs=model_lib.Observation.from_dict(jax.tree.map(lambda x:jnp.asarray(x)[None,...],inputs))
    hidden=jax.device_get(forward(obs))
    for name,x in hidden.items():
     assert np.isfinite(x).all()
     for dim in [1024,4096]:rows.setdefault(f'{name}_d{dim}',[]).append(sketch(x,dim))
   np.savez_compressed(dest,**{k:np.stack(v) for k,v in rows.items()})
   count+=3;atomic(out/'PROGRESS.json',dict(utc=now(),rows=count,requested=3 if smoke else 360))
 atomic(out/'RESULT.json',dict(complete=not missing,rows=count,requested=3 if smoke else 360,missing=missing,checkpoint=d['checkpoint'],last_layer_only=True,policy_trained=False))
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--model',choices=['expanded_plain','expanded_bn'],required=True);p.add_argument('--smoke',action='store_true');a=p.parse_args();main(a.model,a.smoke)
