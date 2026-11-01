"""Opt-in read-only Pi0 loss/gradient interface probe; never updates weights.

Default is a stdlib-only PLAN. --inspect-inputs runs original transforms on CPU,
without loading model weights. --run requires one explicitly selected idle A100
GPU and performs exactly one real auxiliary loss/value-and-grad evaluation.
No optimizer, checkpoint save, rollout, or claim of policy improvement is used.
"""
from __future__ import annotations
import argparse
import csv
import datetime as dt
import gc
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import socket
import subprocess
import sys
import threading
import time
import urllib.parse
import xml.etree.ElementTree as ET

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
DEFAULT_PACK=HERE/'packs/same_start_train_20261026_v1'
DEFAULT_CHECKPOINT=ROOT/'checkpoints/pi05_aloha_full_base/s3B_ep0_29_5k_g8/5000'
DEFAULT_NORM=ROOT.parent/'20261019_pi05_control_confirmation/assets/official_training/pi05_aloha_full_base/fore/robotwin2_clean50x50_official_pi05/norm_stats.json'
EXPECTED_HOST='deepx-a100-40g-3'


def now():return dt.datetime.now(dt.timezone.utc).isoformat()
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def source_files():
    return [Path(__file__),HERE/'common_input_fm.py',HERE/'policy_endpoint.py',HERE/'paired_runtime.py',
            HERE/'build_same_start_pairs.py',ROOT/'training/eae_config.py',
            ROOT/'code/pi05/src/openpi/models/pi0.py',ROOT/'code/pi05/src/openpi/models/pi0_config.py',
            ROOT/'code/pi05/src/openpi/transforms.py']
def source_sha():return {str(p.relative_to(ROOT)):sha(p) for p in source_files()}
def stat_tree(root):
    return {str(p.relative_to(root)):[p.stat().st_size,p.stat().st_mtime_ns]
            for folder in ('params','assets') for p in sorted((root/folder).rglob('*')) if p.is_file()}


class Reporter:
    def __init__(self,directory):
        self.directory=directory;self.lock=threading.RLock();self.value=dict(protocol='real_policy_readonly_gradient_v1',pid=os.getpid(),host=socket.gethostname(),created_utc=now(),optimizer_steps=0,checkpoint_writes=0,rollout_effectiveness_claimed=False)
    def update(self,**values):
        with self.lock:
            self.value.update(values,heartbeat_utc=now())
            tmp=self.directory/('report.'+str(os.getpid())+'.'+str(threading.get_ident())+'.tmp')
            with tmp.open('w') as f:json.dump(self.value,f,indent=2,allow_nan=False);f.write('\n');f.flush();os.fsync(f.fileno())
            os.replace(tmp,self.directory/'report.json')
            return dict(self.value)


def gpu_snapshot(device):
    result=subprocess.run(['nvidia-smi','-i',str(device),'--query-gpu=index,uuid,name,memory.used,memory.total,utilization.gpu','--format=csv,noheader,nounits'],check=True,capture_output=True,text=True,timeout=15)
    rows=list(csv.reader(result.stdout.splitlines()))
    if len(rows)!=1:raise RuntimeError('Selected GPU is not unique')
    index,uid,name,used,total,util=[x.strip() for x in rows[0]]
    return dict(index=int(index),uuid=uid,name=name,memory_mib=int(used),total_mib=int(total),utilization=int(util))

def require_idle_gpu(device):
    if socket.gethostname()!=EXPECTED_HOST:raise RuntimeError('Read-only probe is authorized only on the expected A100-3 host')
    snapshot=gpu_snapshot(device)
    xml=subprocess.run(['nvidia-smi','-i',str(device),'-q','-x'],check=True,capture_output=True,text=True,timeout=15)
    processes=ET.fromstring(xml.stdout).findall('.//processes/process_info')
    if 'A100' not in snapshot['name'] or snapshot['memory_mib']>64 or processes:
        raise RuntimeError('Selected A100 must have <=64MiB and no compute or graphics processes; no process is killed')
    return snapshot


def start_memory_sampler(args,report):
    stop=threading.Event()
    def loop():
        peak=0;samples=0
        while not stop.is_set():
            try:
                sample=gpu_snapshot(args.device);peak=max(peak,sample['memory_mib']);samples+=1
                report.update(gpu_memory_peak_mib=peak,gpu_memory_samples=samples,last_gpu_snapshot=sample)
            except (OSError,ValueError,subprocess.SubprocessError) as error:report.update(gpu_monitor_error=str(error))
            stop.wait(10)
    thread=threading.Thread(target=loop,daemon=True);thread.start()
    return stop,thread


def local_artifacts_only():
    """Use existing local artifacts only; do not download/expire shared cache."""
    from openpi.shared import download
    resolved={}
    def resolver(url,**kwargs):
        parsed=urllib.parse.urlparse(str(url))
        path=Path(str(url)) if not parsed.scheme else Path(os.environ.get('OPENPI_DATA_HOME','~/.cache/openpi')).expanduser()/parsed.netloc/parsed.path.strip('/')
        path=path.resolve()
        if not path.exists():raise FileNotFoundError('Required local artifact absent; no network request: '+str(path))
        resolved[str(url)]=str(path)
        return path
    download.maybe_download=resolver
    return resolved


def setup_inputs(args,report):
    import numpy as np
    import jax
    sys.path.insert(0,str(ROOT/'training'))
    import eae_config
    eae_config.prepare_imports()
    artifacts=local_artifacts_only()
    from paired_runtime import PairStream
    _,cfg=eae_config.build_config(variant='check',exp_name='readonly_gradient_interface_probe',fsdp_devices=1,
                                init_params=str(args.checkpoint/'params'),overrides={'ck_pc_w':0.0,'ck_counterfactual_prompt':False})
    data_cfg=cfg.data.create(cfg.assets_dirs,cfg.model)
    norm_path=Path(cfg.assets_dirs)/data_cfg.asset_id/'norm_stats.json'
    if (norm_path.resolve()!=args.norm_stats.resolve() or sha(norm_path)!=sha(args.pack/'norm_stats.json')
            or cfg.data.adapt_to_pi is not False or cfg.data.use_delta_joint_actions is not True):
        raise RuntimeError('Original Aloha/delta/B0 normalization contract differs')
    checkpoint_norm=args.checkpoint/'assets'/data_cfg.asset_id/'norm_stats.json'
    if sha(checkpoint_norm)!=sha(norm_path):raise RuntimeError('v2 checkpoint assets normalization differs from original B0 stats')
    metadata=json.loads((args.pack/'metadata.json').read_text())
    if args.pair_index:
        indices=args.pair_index
    else:
        indices=[i for i,p in enumerate(metadata['pairs']) if metadata['groups'][p['group_index']]['physical_scope'].startswith('full_initial_physical_state_match')][:args.batch_size]
    if len(indices)!=args.batch_size or len(set(indices))!=len(indices):raise ValueError('Need exactly batch_size unique valid pair indices')
    if any(i<0 or i>=len(metadata['pairs']) for i in indices):raise ValueError('Pair index outside pack')
    report.update(stage='PREPARING_ORIGINAL_TRANSFORMS',pair_indices=indices)
    stream=PairStream(args.pack,data_cfg,args.batch_size,0,None,args.out/'input_trace')
    stream.order=np.asarray(indices,dtype=np.int64);stream.cursor=0;stream.epoch=0
    batch=stream.next();stream.trace.close()
    oa,aa,ob,ab,mask=batch
    records=[];maximum_error=0.0
    for row,index in enumerate(indices):
        independent=stream.dataset.normalized_pair_for_audit(index)
        for actual,expected in [(aa[row],independent['actions'][0]),(ab[row],independent['actions'][1]),(oa.state[row],independent['state'])]:
            maximum_error=max(maximum_error,float(np.max(np.abs(np.asarray(actual)-expected))))
        info=stream.dataset.get_meta(index)
        records.append(dict(pair_index=index,group_id=info['group']['group_id'],physical_scope=info['group']['physical_scope'],caption_a=info['branch_a']['caption'],caption_b=info['branch_b']['caption'],valid_horizon=int(np.asarray(mask[row]).sum())))
    if maximum_error>1e-5:raise RuntimeError('Original transformed actions/state differ from independent raw14->delta->quantile->pad32 calculation')
    report.update(stage='INPUTS_VERIFIED',input_contract=dict(actions_shape=list(aa.shape),mask_shape=list(mask.shape),independent_norm_max_abs_error=maximum_error,original_norm_stats_sha256=sha(norm_path),pack_manifest_sha256=sha(args.pack/'manifest.json'),pairs=records,local_artifacts=artifacts))
    # Select a seed using only input-side eligibility, before any model prediction.
    # Both compared modes use the identical resulting pair/noise/time/augmentation draw.
    from common_input_fm import prepare_pair_inputs
    for seed in range(args.seed,args.seed+256):
        rng=jax.random.key(seed);_,noise_key,time_key,anchor_key=jax.random.split(rng,4)
        z=jax.random.normal(noise_key,aa.shape)
        t=jax.random.beta(time_key,1.5,1,aa.shape[:1])*.999+.001
        anchor=jax.random.bernoulli(anchor_key,.5,aa.shape[:1]).astype('int32')
        prepared=prepare_pair_inputs(aa,ab,z,t,anchor=anchor,valid_horizon_mask=mask,mode='common')
        if bool(np.any(np.asarray(prepared.active_pair))):break
    else:raise RuntimeError('No input-eligible common pair in 256 seed draws; no model/GPU optimization is attempted')
    report.update(input_rng=dict(requested_seed=args.seed,selected_seed=seed,selection='first input-only common eligibility; no model outputs inspected',times=np.asarray(t).tolist(),anchors=np.asarray(anchor).tolist(),eligible=np.asarray(prepared.eligible_pair).tolist(),overlap_sq=np.asarray(prepared.overlap_sq).tolist()))
    return cfg,batch,rng


def gradient_groups(gradients):
    import jax.numpy as jnp
    names=('all','action_out_proj','PaliGemma_action_expert','PaliGemma_other','check_head')
    groups={n:dict(squared_norm=jnp.array(0.,jnp.float32),finite=jnp.array(True),leaves=0,elements=0,max_abs=jnp.array(0.,jnp.float32)) for n in names}
    padding=jnp.array(0.,jnp.float32)
    for path,value in gradients.flat_state().items():
        array=value.value;parts=tuple(map(str,path));key='/'.join(parts)
        memberships=['all']
        if parts[0]=='action_out_proj':memberships.append('action_out_proj')
        if parts[0].startswith('ck_'):memberships.append('check_head')
        if parts[:2]==('PaliGemma','llm') and any(p.endswith('_1') for p in parts):memberships.append('PaliGemma_action_expert')
        elif parts[0]=='PaliGemma':memberships.append('PaliGemma_other')
        fp=array.astype(jnp.float32);norm=jnp.sum(jnp.square(fp));finite=jnp.all(jnp.isfinite(array));maximum=jnp.max(jnp.abs(fp))
        for name in memberships:
            g=groups[name];g['squared_norm']+=norm;g['finite']&=finite;g['leaves']+=1;g['elements']+=array.size;g['max_abs']=jnp.maximum(g['max_abs'],maximum)
        if parts[0]=='action_out_proj' and array.shape[-1]==32:padding=jnp.maximum(padding,jnp.max(jnp.abs(fp[...,14:])))
    return dict(groups={name:dict(norm=jnp.sqrt(g['squared_norm']),finite=g['finite'],leaves=jnp.asarray(g['leaves'],jnp.uint32),elements=jnp.asarray(g['elements'],jnp.uint32),max_abs=g['max_abs']) for name,g in groups.items()},output_padding_grad_max_abs=padding)


def host_values(value):
    import jax
    import numpy as np
    def convert(x):
        if isinstance(x,dict):return {k:convert(v) for k,v in x.items()}
        a=np.asarray(jax.device_get(x))
        if a.shape:raise ValueError('Probe reports must contain scalar diagnostics')
        result=a.item()
        return None if isinstance(result,float) and not math.isfinite(result) else result
    return convert(value)


def run_probe(args,report):
    import jax
    import jax.numpy as jnp
    from flax import nnx
    cfg,batch,rng=setup_inputs(args,report)
    from openpi.models import model as base
    from paired_runtime import auxiliary_loss
    report.update(stage='LOADING_REAL_V2_PARAMS',parameter_dtype='float32',checkpoint=str(args.checkpoint))
    source_stat=stat_tree(args.checkpoint)
    model=cfg.model.load(base.restore_params(args.checkpoint/'params',dtype=jnp.float32));model.train()
    before=nnx.state(model,nnx.Param)
    report.update(stage='COMPILING_AND_EVALUATING_REAL_AUX_GRADIENT',mode=args.mode)
    def objective(m,inputs,key):return auxiliary_loss(m,inputs,key,mode=args.mode,train=True)
    evaluate=nnx.jit(nnx.value_and_grad(objective,has_aux=True))
    began=time.monotonic();(value,metrics),gradients=evaluate(model,batch,rng);jax.block_until_ready(value)
    report.update(stage='REDUCING_REAL_GRADIENTS',loss=float(value),gradient_evaluation_elapsed_s=time.monotonic()-began)
    summary=host_values(jax.jit(gradient_groups)(gradients));metrics=host_values(metrics)
    after=nnx.state(model,nnx.Param)
    old_flat,new_flat=before.flat_state(),after.flat_state()
    if set(old_flat)!=set(new_flat):raise RuntimeError('Model parameter paths changed despite no optimizer')
    equality=jnp.array(True)
    for path,item in old_flat.items():equality=equality&jnp.all(item.value==new_flat[path].value)
    unchanged=bool(equality)
    report.update(gradient_summary=summary,metrics=metrics,parameters_exactly_unchanged=unchanged,
                  checkpoint_files_stat_unchanged=source_stat==stat_tree(args.checkpoint))
    groups=summary['groups']
    if not unchanged or source_stat!=stat_tree(args.checkpoint):raise RuntimeError('Read-only model/checkpoint invariant failed')
    if not all(g['finite'] for g in groups.values()) or not math.isfinite(float(value)):raise RuntimeError('Nonfinite real-model loss or gradients')
    for name in ('action_out_proj','PaliGemma_action_expert'):
        if groups[name]['leaves']<1 or not groups[name]['norm'] or groups[name]['norm']<=0:raise RuntimeError('Required real-policy gradient absent: '+name)
    if groups['check_head']['leaves']<1 or groups['check_head']['norm']!=0:raise RuntimeError('Check-head gradients must be present-as-zero in this loss-only probe')
    if summary['output_padding_grad_max_abs']!=0:raise RuntimeError('Unused output18 coordinates have a gradient')
    if args.mode=='common' and metrics['pair_active_fraction']<=0:raise RuntimeError('Real common-mode correction never activated')
    del gradients,evaluate,model,before,after,old_flat,new_flat
    gc.collect();jax.clear_caches()
    report.update(stage='PASS_READONLY_REAL_GRADIENT_INTERFACE',status='PASS',cuda_context_released_on_process_exit=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    mode=p.add_mutually_exclusive_group();mode.add_argument('--run',action='store_true');mode.add_argument('--inspect-inputs',action='store_true');mode.add_argument('--plan',action='store_true')
    p.add_argument('--pack',type=Path,default=DEFAULT_PACK);p.add_argument('--checkpoint',type=Path,default=DEFAULT_CHECKPOINT);p.add_argument('--norm-stats',type=Path,default=DEFAULT_NORM)
    p.add_argument('--out',type=Path);p.add_argument('--device',type=int,default=7);p.add_argument('--batch-size',type=int,choices=(1,2),default=1);p.add_argument('--pair-index',type=int,action='append');p.add_argument('--seed',type=int,default=0);p.add_argument('--mode',choices=('paired','common'),default='common');a=p.parse_args()
    a.pack=a.pack.resolve();a.checkpoint=a.checkpoint.resolve();a.norm_stats=a.norm_stats.resolve()
    a.out=(a.out or ROOT/'validation/loss_common_input_20261026/real_policy_probe'/dt.datetime.now(dt.timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ')).resolve()
    if not a.out.is_relative_to(ROOT/'validation/loss_common_input_20261026'):raise ValueError('Probe artifacts must remain under its own validation root')
    if not a.run and not a.inspect_inputs:
        print(json.dumps(dict(status='PLAN_ONLY',gpu_used=False,writes=False,optimizer_steps=0,checkpoint_writes=0,pack=str(a.pack),checkpoint=str(a.checkpoint),out=str(a.out),device=a.device,batch_size=a.batch_size,mode=a.mode,source_sha256=source_sha(),estimated_gpu_memory_mib=[40000,70000],estimate_scope='batch1 full real FP32 params/backward; measured peak required, not guaranteed',run_requires_explicit_flag=True),indent=2));return
    if a.out.exists():raise FileExistsError('Preserve prior probe attempt and use a fresh output path')
    gpu_lock=None
    if a.run:
        lock_path=ROOT/'validation/loss_common_input_20261026'/('gpu'+str(a.device)+'_probe.lock')
        gpu_lock=lock_path.open('a')
        fcntl.flock(gpu_lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    snapshot=require_idle_gpu(a.device) if a.run else None
    os.environ.update(CUDA_VISIBLE_DEVICES=str(a.device) if a.run else '',JAX_PLATFORMS='cuda' if a.run else 'cpu',XLA_PYTHON_CLIENT_PREALLOCATE='false',XLA_PYTHON_CLIENT_ALLOCATOR='platform',PYTHONDONTWRITEBYTECODE='1',OMP_NUM_THREADS='4',OPENBLAS_NUM_THREADS='1',HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1')
    if hasattr(os,'sched_getaffinity'):
        available=sorted(os.sched_getaffinity(0));os.sched_setaffinity(0,set(available[:4]))
    a.out.mkdir(parents=True);report=Reporter(a.out);sources=source_sha();report.update(status='RUNNING',stage='START',source_sha256=sources,initial_gpu_snapshot=snapshot,read_only_gpu_probe=a.run,gpu_advisory_lock=str(lock_path) if a.run else None)
    stop=thread=None
    try:
        if a.run:stop,thread=start_memory_sampler(a,report);run_probe(a,report)
        else:setup_inputs(a,report);report.update(status='PASS_INPUTS_ONLY',stage='PASS_ORIGINAL_TRANSFORMS_NO_MODEL',model_loaded=False,gpu_used=False)
        if source_sha()!=sources:raise RuntimeError('Probe dependency source changed during execution; preserve as failed')
    except BaseException as error:
        report.update(status='FAILED_PRESERVED',stage='FAILED',error=type(error).__name__+': '+str(error));raise
    finally:
        if stop:stop.set();thread.join(timeout=20)
        if gpu_lock:gpu_lock.close()
    print(json.dumps(dict(status=report.value['status'],report=str(a.out/'report.json'),report_sha256=sha(a.out/'report.json')),indent=2))


if __name__=='__main__':main()
