"""Read-only fixed-batch attribution of cmdchan error to executed/padded dimensions.

This is a 16-example diagnostic, not a reconstruction of full training logs or a rollout.
No model/training core is changed. Run inside a100ns, with new files on shared /data.
"""
import datetime
import fcntl
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import types
from collections import defaultdict

SOURCE = Path('/data/yandong.wang/workspace/fore/v2/runs/20261020_eae')
SHARED = Path('/data/yandong_claude_xfer/fore_eae')
OUT = Path(sys.argv[1])
START = time.time()
report = dict(status='STARTING', utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
              sample_count=16, rollout=False, full_training_log_decomposition=False,
              train_augmentation=False, temporal_scope='all 50 frames, matching current training objective',
              diagnostic_seed=20261103, noise_time_seed=37)


def write():
    report['seconds'] = time.time()-START
    temp = OUT.with_suffix('.pending.json')
    temp.write_text(json.dumps(report, indent=2)+'\n');temp.replace(OUT)
    print(json.dumps({k:v for k,v in report.items() if k not in ('samples','per_sample')}, indent=2), flush=True)


locks = []
for directory in (SOURCE/'validation', SOURCE/'validation/recovery_20261026'):
    lock = (directory/'gpu0.lock').open('a')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB);locks.append(lock)
uuids = subprocess.check_output(['nvidia-smi','--query-gpu=index,uuid','--format=csv,noheader'], text=True)
gpu0 = next(line.split(',')[1].strip() for line in uuids.splitlines() if line.split(',')[0].strip()=='0')
apps = subprocess.check_output(['nvidia-smi','--query-compute-apps=gpu_uuid,pid','--format=csv,noheader'], text=True)
if any(line.split(',')[0].strip()==gpu0 for line in apps.splitlines()):
    report.update(status='WAIT_GPU0',gpu_apps=apps);write();raise SystemExit(3)
report['gpu0_uuid']=gpu0

HERE=SOURCE/'training/cmdchan_20261103'
sys.path.insert(0,str(HERE))
os.environ['CMDCHAN_LEROBOT_HOME']=str(SHARED/'training/h20_public_base_20261026/lerobot')
os.environ['CMDCHAN_DATASET_CACHE']=str(SHARED/'training/h20_public_base_20261026/hf_datasets_cache')
import smoke_cmdchan as smoke
import cmdchan_data
import jax
import jax.numpy as jnp
import numpy as np
from flax import traverse_util
from openpi.models import model as bm,pi0
from openpi.shared import nnx_utils

report['source_sha256']={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in HERE.glob('*.py')}
_,config,raw,ds=smoke.pipeline(SHARED/'training/cf_demos/dev8_ep0_29_plus_motion_20261026',base_init=False)
extra=raw._extra;n=len(raw._base)
windows=cmdchan_data.branch_windows(extra._segments,extra._state)
rng=np.random.default_rng(report['diagnostic_seed'])
by_kind=defaultdict(list)
for i in windows:by_kind[extra._segments[i]['kind']].append(i)
for ids in by_kind.values():rng.shuffle(ids)
pick_segments=[]
while len(pick_segments)<8:
    for kind in sorted(by_kind):
        if by_kind[kind] and len(pick_segments)<8:pick_segments.append(by_kind[kind].pop())
first_position={}
for i,f in enumerate(extra._frames):first_position.setdefault(int(f),i)
choices=[]
for seg_i in pick_segments:
    seg=extra._segments[seg_i];frame=seg['lo']+int(rng.integers(min(windows[seg_i],seg['hi']-seg['lo'])))
    choices.append(dict(dataset_index=n+first_position[frame],scope='branch',segment=seg_i,frame=frame,
                        kind=seg['kind'],group=seg['group'],caption=seg['caption']))
keep=[i for i,s in enumerate(extra._segments) if s['lo']+windows.get(i,0)+cmdchan_data.GAP<s['hi']]
for seg_i in rng.choice(keep,size=4,replace=False):
    seg_i=int(seg_i);seg=extra._segments[seg_i]
    frame=int(rng.integers(seg['lo']+windows.get(seg_i,0)+cmdchan_data.GAP,seg['hi']))
    choices.append(dict(dataset_index=n+first_position[frame],scope='cf_preserve',segment=seg_i,frame=frame,
                        kind=seg['kind'],group=seg['group'],caption=seg['caption']))
for index in rng.choice(n,size=4,replace=False):
    choices.append(dict(dataset_index=int(index),scope='base_preserve'))
items=[ds[row['dataset_index']] for row in choices]
batch=jax.tree.map(lambda *v:np.stack(v),*items)
actions=jnp.asarray(batch.pop('actions'));obs=bm.Observation.from_dict(jax.tree.map(jnp.asarray,batch))
weights=np.asarray(obs.cmdchan_w)
assert weights.tolist()==[1.]*8+[0.]*8
for row in choices:row['dataset_index']=int(row['dataset_index'])
report.update(status='DATA_READY',samples=choices,weights=weights.tolist(),plan=extra.plan_stats,
              actions_shape=list(actions.shape),data_seconds=time.time()-START)
h=hashlib.sha256()
for leaf in jax.tree.leaves((batch,actions)):
    a=np.asarray(leaf);h.update(str((a.shape,str(a.dtype))).encode());h.update(a.tobytes())
report['input_sha256']=h.hexdigest();write()

base_path=SOURCE/'checkpoints/pi05_aloha_full_base/motiona100_20261027_v2_push_s42/5000/params'
trained_path=SHARED/'checkpoints/pi05_aloha_full_base/cmdchan_20261103_channel_s42/3000/params'
trained=bm.restore_params(str(trained_path),restore_type=np.ndarray)
base=bm.restore_params(str(base_path),restore_type=np.ndarray)
flat_trained=traverse_util.flatten_dict(trained,sep='/');flat_base=traverse_util.flatten_dict(base,sep='/')
different=[key for key,value in flat_base.items() if key not in flat_trained or not np.array_equal(value,flat_trained[key])]
report['base_parameter_comparison']=dict(leaves=len(flat_base),different=different,all_equal=not different)
if different:raise RuntimeError('Frozen base weights differ; cannot label within-model v_base as FM42')
model=config.model.load(trained,remove_extra_params=False)
report.update(status='MODEL_READY',base_checkpoint=str(base_path),channel_checkpoint=str(trained_path));write()


def vectors(self,key,observation,actions):
    preprocess_key,noise_key,time_key=jax.random.split(key,3)
    native=smoke.cm.native(observation)
    native=bm.preprocess_observation(preprocess_key,native,train=False)
    noise=jax.random.normal(noise_key,actions.shape)
    timestep=jax.random.beta(time_key,1.5,1,actions.shape[:-2])*.999+.001
    x=timestep[...,None,None]*noise+(1-timestep[...,None,None])*actions
    target=noise-actions
    pt,pm,pa=self.embed_prefix(native)
    st,sm,sa,cond=self.embed_suffix(native,x,timestep)
    mask=jnp.concatenate([pm,sm],axis=1);ar=jnp.concatenate([pa,sa],axis=0)
    (prefix,suffix),_=self.PaliGemma.llm([pt,st],mask=pi0.make_attn_mask(mask,ar),
        positions=jnp.cumsum(mask,axis=1)-1,adarms_cond=[None,cond])
    hidden=suffix[:,-self.action_horizon:]
    velocity=self.action_out_proj(hidden)
    delta=self._delta(hidden,prefix,pm)
    return velocity,delta,target,timestep


velocity,delta,target,timestep=nnx_utils.module_jit(types.MethodType(vectors,model))(
    jax.random.key(report['noise_time_seed']),obs,actions)
velocity,delta,target,timestep=map(np.asarray,(velocity,delta,target,timestep))
np.savez(OUT.with_name('VECTORS.npz'),base_velocity=velocity,delta=delta,target=target,t=timestep,
         branch=weights,actions=np.asarray(actions))
before=(velocity-target)**2;after=(velocity+delta-target)**2;energy=delta**2
scopes={'branch':weights==1,'preserve':weights==0,
        'cf_preserve':np.array([r['scope']=='cf_preserve' for r in choices]),
        'base_preserve':np.array([r['scope']=='base_preserve' for r in choices])}
dimensions={'executed14':slice(0,14),'padded18':slice(14,32),'all32':slice(0,32)}
result={}
for name,selected in scopes.items():
    result[name]={}
    for dim,sl in dimensions.items():
        b=float(before[selected,:,sl].mean());a=float(after[selected,:,sl].mean());e=float(energy[selected,:,sl].mean())
        result[name][dim]=dict(base_mse=b,channel_mse=a,mse_change=a-b,
                              relative_improvement=1-a/b if b else None,
                              delta_mean_square=e,delta_rms=float(np.sqrt(e)),samples=int(selected.sum()))
    real=14*(result[name]['executed14']['base_mse']-result[name]['executed14']['channel_mse'])
    pad=18*(result[name]['padded18']['base_mse']-result[name]['padded18']['channel_mse'])
    result[name]['weighted_mse_reduction']=dict(executed14=real/32,padded18=pad/32,
        executed14_share=real/(real+pad) if real+pad else None)
report.update(status='COMPLETE',result=result,timesteps=timestep.tolist(),
              per_sample=[dict(sample=i,scope=choices[i]['scope'],executed14_base=float(before[i,:,:14].mean()),
                               executed14_channel=float(after[i,:,:14].mean()),padded18_base=float(before[i,:,14:].mean()),
                               padded18_channel=float(after[i,:,14:].mean())) for i in range(len(weights))],
              source_unchanged=report['source_sha256']=={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in HERE.glob('*.py')})
write()
