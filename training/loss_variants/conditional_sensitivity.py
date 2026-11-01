"""Read-only conditional action-field sensitivity and correct-target diagnostic.

Default PLAN is stdlib-only and writes nothing. --freeze saves a fixed selection
without importing the model stack. --run explicitly uses a single idle A100 GPU.
A large/small ratio is NEVER a pass/fail bridge criterion. Common-input and
own-input results remain separate; low-t common inputs may be off-manifold.
"""
from __future__ import annotations
import argparse
import datetime as dt
import gc
import hashlib
import json
import math
import os
from pathlib import Path
import sys
import time

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
CONTROL=ROOT.parent/'20261019_pi05_control_confirmation'
DEFAULT_PACK=HERE/'packs/same_start_validation_with_motion_20261026_v1'
MODEL_SPECS={
    'b0':dict(variant='base',checkpoint=str(CONTROL/'checkpoints/pi05_aloha_full_base/robotwin2_clean50x50_seed42_50k/30000')),
    'ctrl':dict(variant='check',checkpoint=str(ROOT/'checkpoints/pi05_aloha_full_base/s3B_ctrl_5k_g8/5000')),
    'v2':dict(variant='check',checkpoint=str(ROOT/'checkpoints/pi05_aloha_full_base/s3B_ep0_29_5k_g8/5000')),
    'cf10':dict(variant='check',checkpoint=str(ROOT/'checkpoints/pi05_aloha_full_base/g4_v2_cf10_s42/5000')),
}
KIND_SETS={'arm':{'arm','true'},'object':{'object','true'},'motion':{'motion','true'}}


def now():return dt.datetime.now(dt.timezone.utc).isoformat()
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def write_new(path,value):
    with path.open('x') as f:json.dump(value,f,indent=2,allow_nan=False);f.write('\n')
def source_sha():
    names=['conditional_sensitivity.py','real_policy_probe.py','policy_endpoint.py','paired_runtime.py','common_input_fm.py','build_same_start_pairs.py']
    return {str((HERE/n).relative_to(ROOT)):sha(HERE/n) for n in names}


def select_cases(metadata,per_kind,kinds_to_use=('arm','object','motion')):
    """Metadata-only, task-first then scene-diverse; never inspect model scores."""
    selected=[]
    for kind in kinds_to_use:
        kinds=KIND_SETS[kind]
        candidates=[]
        for index,pair in enumerate(metadata['pairs']):
            if set(pair['kind'].split('|'))!=kinds:continue
            group=metadata['groups'][pair['group_index']]
            candidates.append(dict(pair_index=index,kind=kind,task=group['task'],seed=group['actual_seed'],episode=group['episode'],group_id=group['group_id'],physical_scope=group['physical_scope'],caption_a=metadata['branches'][pair['branch_a']]['caption'],caption_b=metadata['branches'][pair['branch_b']]['caption']))
        chosen=[];tasks=set();scenes=set()
        for unique_task in (True,False):
            for case in candidates:
                scene=(case['task'],case['seed'])
                if scene in scenes or (unique_task and case['task'] in tasks):continue
                chosen.append(case);tasks.add(case['task']);scenes.add(scene)
                if len(chosen)==per_kind:break
            if len(chosen)==per_kind:break
        if len(chosen)!=per_kind:raise ValueError(f'FAIL_UNSUPPORTED: Need {per_kind} distinct-scene {kind} positive pairs; found {len(chosen)}')
        selected+=chosen
    return selected


def make_plan(args):
    pack=args.pack.resolve();manifest_path=pack/'manifest.json';meta_path=pack/'metadata.json'
    base=dict(protocol='conditional_sensitivity_v1',created_utc=now(),gpu_used=False,writes=False,
              pack=str(pack),models={k:MODEL_SPECS[k] for k in args.models},times=args.times,anchors=args.anchors,
              panels=['common_input','own_input'],draws=args.draws,seed=args.seed,per_kind=args.per_kind,kinds=args.kinds,
              ratio_definition='L2(vB-vA)/(L2(vA)+L2(vB)+epsilon), masked real14 and common valid horizon',
              epsilon=args.epsilon,near_target_rms_epsilon=args.near_target_rms,
              source_sha256=source_sha(),read_only=True,inference_only=True,optimizer_updates=0,checkpoint_writes=0,
              ratio_is_not_a_success_gate=True,param_dtype='float32',estimated_gpu_memory_mib=[20000,40000],
              whole_model_scene_holdout_claimed=False,
              interpretation='Existing v2 may have seen private ep20-29 CF scenes/branches. Validation means held out from the NEW paired objective pack, not every old checkpoint.',
              noise_contract='One seeded Gaussian per(pair_index,draw) shared across all times, panels, anchors and models; no GPU/shard in seed')
    if not manifest_path.exists():return dict(base,status='WAITING_VALIDATION_PACK',cases=[])
    manifest=json.loads(manifest_path.read_text())
    if manifest.get('status')!='PASS' or manifest.get('protocol')!='same_start_positive_pairs_v1':raise ValueError('Invalid same-start pair pack')
    if manifest.get('split')!='validation' and not args.allow_train_pack:raise ValueError('Use validation pack; in-sample diagnostic requires explicit --allow-train-pack')
    if sha(meta_path)!=manifest['outputs']['metadata.json']['sha256']:raise ValueError('Pack metadata checksum differs')
    try:cases=select_cases(json.loads(meta_path.read_text()),args.per_kind,args.kinds)
    except ValueError as error:return dict(base,status='FAIL_UNSUPPORTED',cases=[],reason=str(error),pack_manifest_sha256=sha(manifest_path),pack_split=manifest['split'])
    # Own-input is anchor-independent and is evaluated exactly once per t.
    rows=len(cases)*len(args.times)*(len(args.anchors)+1)*args.draws*len(args.models)
    return dict(base,status='PLAN_READY',pack_manifest_sha256=sha(manifest_path),pack_split=manifest['split'],cases=cases,expected_rows=rows,
                selection='Fixed metadata order; distinct task first, then distinct scene; no action-separation or outcome filtering',
                pack_holdout_caveat=manifest.get('holdout_caveat'))


def condition_metrics(va,vb,xa,xb,aa,ab,valid_horizon,time,*,panel,real_dims=14,epsilon=1e-8,near_target_rms=1e-3):
    """Pure NumPy numerical contract; no network/model/GPU or hidden threshold."""
    import numpy as np
    arrays=[np.asarray(x,dtype=np.float64) for x in (va,vb,xa,xb,aa,ab)]
    shape=arrays[0].shape
    if len(shape)!=2 or shape[-1]<real_dims or any(x.shape!=shape for x in arrays):raise ValueError('Expected six same-shape[H,D] arrays')
    valid=np.asarray(valid_horizon,dtype=bool)
    if valid.shape!=(shape[0],) or not valid.any() or not 0<float(time)<=1 or panel not in ('common_input','own_input'):raise ValueError('Invalid horizon/time/panel')
    mask=np.broadcast_to(valid[:,None],(shape[0],real_dims))
    def v(x):return x[:,:real_dims][mask]
    vA,vB,xA,xB,aA,aB=map(v,arrays)
    if not all(np.isfinite(x).all() for x in (vA,vB,xA,xB,aA,aB)):raise ValueError('Nonfinite scored real coordinates')
    if panel=='common_input' and not np.array_equal(xA,xB):raise ValueError('Common panel must have exactly equal noisy inputs')
    n=len(vA);na=float(np.linalg.norm(vA));nb=float(np.linalg.norm(vB));dv=vB-vA;nd=float(np.linalg.norm(dv));symmetric=na+nb
    pred_a=xA-time*vA;pred_b=xB-time*vB;target_delta=aB-aA;endpoint_delta=pred_b-pred_a
    nt=float(np.linalg.norm(target_delta));npred=float(np.linalg.norm(endpoint_delta));dot=float(endpoint_delta@target_delta)
    sep_rms=nt/math.sqrt(n);near=sep_rms<=near_target_rms
    cosine=dot/(nt*npred) if nt>epsilon and npred>epsilon else None
    def mse(x,y):return float(np.mean(np.square(x-y)))
    distances=dict(AA=mse(pred_a,aA),AB=mse(pred_a,aB),BA=mse(pred_b,aA),BB=mse(pred_b,aB))
    margin=distances['AB']+distances['BA']-distances['AA']-distances['BB']
    projection=dot/(nt*nt) if nt>epsilon else None
    orthogonal=endpoint_delta-(projection*target_delta if projection is not None else 0)
    delta_full=arrays[5][:,:real_dims]-arrays[4][:,:real_dims]
    multiplier=((1-time)/time)**2
    overlap=multiplier*float(target_delta@target_delta)
    full_finite=bool(np.isfinite(delta_full).all())
    full_overlap=multiplier*float(np.square(delta_full).sum()) if full_finite else None
    velocity_target_delta=-target_delta/(time if panel=='common_input' else 1.)
    velocity_target_norm=float(np.linalg.norm(velocity_target_delta))
    velocity_direction=float(dv@velocity_target_delta)/(nd*velocity_target_norm) if nd>epsilon and velocity_target_norm>epsilon else None
    ratio=nd/(symmetric+epsilon)
    return dict(scored_coordinates=n,valid_horizon=int(valid.sum()),velocity_A_l2=na,velocity_B_l2=nb,delta_velocity_l2=nd,
        velocity_A_rms=na/math.sqrt(n),velocity_B_rms=nb/math.sqrt(n),delta_velocity_rms=nd/math.sqrt(n),
        symmetric_norm_sum=symmetric,output_difference_ratio=ratio,conditional_sensitivity_ratio=ratio if panel=='common_input' else None,
        zero_norm_A=na<=epsilon,zero_norm_B=nb<=epsilon,zero_symmetric_norm=symmetric<=epsilon,
        expert_delta_l2=nt,expert_delta_rms=sep_rms,zero_target_separation=nt<=epsilon,near_zero_target_separation=near,
        endpoint_distances_mse=distances,endpoint_distances_rms={k:math.sqrt(x) for k,x in distances.items()},
        endpoint_correct_mse=.5*(distances['AA']+distances['BB']),assignment_margin_mse=margin,assignment_correct=margin>epsilon,assignment_tie=abs(margin)<=epsilon,
        delta_endpoint_l2=npred,delta_endpoint_direction_cosine=cosine,delta_endpoint_projection_gain=projection,
        delta_velocity_correct_target_direction_cosine=velocity_direction,
        delta_velocity_correct_target_l2=velocity_target_norm,
        delta_velocity_vs_correct_target_mse=mse(dv,velocity_target_delta),
        delta_endpoint_orthogonal_rms=float(np.linalg.norm(orthogonal))/math.sqrt(n),
        endpoint_delta_vs_expert_mse=mse(endpoint_delta,target_delta),
        valid14_overlap_sq=overlap,full_input14_overlap_sq=full_overlap,full_input14_finite=full_finite,
        training_common_gate_eligible=time>=.5 and overlap<=4 and nt>1e-6,
        low_time_or_low_overlap_warning=time<.5 or overlap>4,
        direction_scope='Common: delta endpoint=-t*delta v, correct delta v=-(aB-aA)/t. Own: delta endpoint includes delta x and correct diagonal delta v=-(aB-aA); output difference can leak action input identity.')


def summarize(rows):
    import numpy as np
    grouped={}
    for row in rows:
        key=(row['model'],row['kind'],row['time'],row['panel'],row['anchor'])
        grouped.setdefault(key,[]).append(row)
    result=[]
    for key,items in sorted(grouped.items()):
        model,kind,t,panel,anchor=key
        mean=lambda name:float(np.mean([x[name] for x in items]))
        ratios=[x['conditional_sensitivity_ratio'] for x in items if x['conditional_sensitivity_ratio'] is not None]
        directions=[x['delta_endpoint_direction_cosine'] for x in items if x['delta_endpoint_direction_cosine'] is not None and not x['near_zero_target_separation']]
        result.append(dict(model=model,kind=kind,time=t,panel=panel,anchor=anchor,n=len(items),
            conditional_sensitivity_ratio_mean=float(np.mean(ratios)) if ratios else None,
            output_difference_ratio_mean=mean('output_difference_ratio'),delta_velocity_rms_mean=mean('delta_velocity_rms'),
            zero_norm_A_fraction=mean('zero_norm_A'),zero_norm_B_fraction=mean('zero_norm_B'),zero_symmetric_norm_fraction=mean('zero_symmetric_norm'),
            near_zero_target_fraction=mean('near_zero_target_separation'),endpoint_correct_mse_mean=mean('endpoint_correct_mse'),
            assignment_correct_fraction=mean('assignment_correct'),assignment_tie_fraction=mean('assignment_tie'),
            nonnear_direction_n=len(directions),nonnear_direction_cosine_mean=float(np.mean(directions)) if directions else None,
            valid14_overlap_sq_mean=mean('valid14_overlap_sq'),off_training_gate_fraction=1-mean('training_common_gate_eligible')))
    return result


def run(args,plan):
    import real_policy_probe as probe
    import fcntl
    lock=(ROOT/'validation/loss_common_input_20261026'/f'gpu{args.device}_probe.lock').open('a')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    initial=probe.require_idle_gpu(args.device)
    os.environ.update(CUDA_VISIBLE_DEVICES=str(args.device),JAX_PLATFORMS='cuda',XLA_PYTHON_CLIENT_PREALLOCATE='false',XLA_PYTHON_CLIENT_ALLOCATOR='platform',PYTHONDONTWRITEBYTECODE='1',OMP_NUM_THREADS='4',OPENBLAS_NUM_THREADS='1',HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1')
    args.out.mkdir(parents=True);write_new(args.out/'selection.json',plan)
    report=probe.Reporter(args.out);report.update(protocol='conditional_sensitivity_v1',status='RUNNING',stage='IMPORTING',source_sha256=plan['source_sha256'],initial_gpu_snapshot=initial,gpu_used=True,inference_only=True,optimizer_steps=0,checkpoint_writes=0,ratio_is_not_a_success_gate=True)
    stop,thread=probe.start_memory_sampler(args,report)
    rows=[];completed=[]
    try:
        import numpy as np
        import jax
        import jax.numpy as jnp
        from flax import nnx
        sys.path.insert(0,str(ROOT/'training'));import eae_config;eae_config.prepare_imports()
        artifacts=probe.local_artifacts_only()
        from paired_runtime import PairStream
        from policy_endpoint import coupled_observations,predict_velocity,assert_shared_inputs
        from openpi.models import model as base
        _,base_cfg=eae_config.build_config(variant='base',exp_name='readonly_conditional_sensitivity',fsdp_devices=1)
        data_cfg=base_cfg.data.create(base_cfg.assets_dirs,base_cfg.model)
        if base_cfg.data.adapt_to_pi is not False or base_cfg.data.use_delta_joint_actions is not True:raise RuntimeError('Original transform factory differs')
        norm=Path(base_cfg.assets_dirs)/data_cfg.asset_id/'norm_stats.json'
        if sha(norm)!=sha(args.pack/'norm_stats.json'):raise RuntimeError('B0/pack normalization differs')
        # PairStream is the production transform path. Each selected row is
        # fetched once in a frozen order, before any model output is examined.
        stream=PairStream(args.pack,data_cfg,1,args.seed,None,args.out/'input_trace')
        batches={}
        for case in plan['cases']:
            index=case['pair_index'];stream.order=np.array([index]);stream.cursor=0;stream.epoch=0
            oa,aa,ob,ab,valid=stream.next();assert_shared_inputs(oa,ob)
            expected=stream.dataset.normalized_pair_for_audit(index)
            if max(float(np.max(np.abs(np.asarray(aa[0])-expected['actions'][0]))),float(np.max(np.abs(np.asarray(ab[0])-expected['actions'][1]))))>1e-5:raise RuntimeError('Independent original action normalization mismatch')
            oa,ob=coupled_observations(oa,ob,jax.random.key(args.seed),train=False)
            batches[index]=(oa,aa,ob,ab,valid)
        stream.trace.close();report.update(stage='INPUTS_VERIFIED',case_count=len(batches),local_artifacts=artifacts)
        @nnx.jit
        def forward(model,oa,ob,xa,xb,t):return predict_velocity(model,oa,xa,t),predict_velocity(model,ob,xb,t)
        with (args.out/'rows.jsonl').open('x',buffering=1) as rowfile:
            for model_name in args.models:
                spec=MODEL_SPECS[model_name];checkpoint=Path(spec['checkpoint']);stats=probe.stat_tree(checkpoint)
                _,cfg=eae_config.build_config(variant=spec['variant'],exp_name='readonly_conditional_sensitivity',fsdp_devices=1)
                if sha(checkpoint/'assets'/data_cfg.asset_id/'norm_stats.json')!=sha(norm):raise RuntimeError('Model checkpoint normalization differs: '+model_name)
                report.update(stage='LOADING_MODEL',current_model=model_name)
                model=cfg.model.load(base.restore_params(checkpoint/'params',dtype=jnp.float32));model.eval()
                before=nnx.state(model,nnx.Param)
                raw_outputs=[]
                for case in plan['cases']:
                    index=case['pair_index'];oa,aa,ob,ab,valid=batches[index]
                    for draw in range(args.draws):
                        noise=np.random.default_rng(np.random.SeedSequence([args.seed,index,draw,9187])).standard_normal(aa.shape).astype(np.float32)
                        for t in args.times:
                            own_a=t*noise+(1-t)*np.asarray(aa);own_b=t*noise+(1-t)*np.asarray(ab)
                            for panel in ('common_input','own_input'):
                                for anchor in (args.anchors if panel=='common_input' else [None]):
                                    common=own_a if anchor==0 else own_b
                                    xa,xb=(common,common) if panel=='common_input' else (own_a,own_b)
                                    va,vb=forward(model,oa,ob,jnp.asarray(xa),jnp.asarray(xb),jnp.asarray([t],jnp.float32));jax.block_until_ready(va)
                                    va,vb=np.asarray(va),np.asarray(vb)
                                    metrics=condition_metrics(va[0],vb[0],xa[0],xb[0],np.asarray(aa[0]),np.asarray(ab[0]),np.asarray(valid[0]),t,panel=panel,epsilon=args.epsilon,near_target_rms=args.near_target_rms)
                                    row=dict(model=model_name,**case,time=t,anchor=anchor,panel=panel,draw=draw,**metrics)
                                    rowfile.write(json.dumps(row,allow_nan=False)+'\n');rowfile.flush();os.fsync(rowfile.fileno());rows.append(row)
                                    raw_outputs.append(dict(key=[index,t,anchor,panel,draw],va=va[0],vb=vb[0],xa=xa[0],xb=xb[0],aa=np.asarray(aa[0]),ab=np.asarray(ab[0]),valid=np.asarray(valid[0])))
                                    report.update(stage='FORWARD_DIAGNOSTICS',current_model=model_name,rows_done=len(rows),expected_rows=plan['expected_rows'])
                after=nnx.state(model,nnx.Param);old,new=before.flat_state(),after.flat_state()
                unchanged=set(old)==set(new) and all(bool(jnp.all(v.value==new[k].value)) for k,v in old.items())
                if not unchanged or stats!=probe.stat_tree(checkpoint):raise RuntimeError('Read-only model/checkpoint invariant failed')
                keys=[r['key'] for r in raw_outputs]
                np.savez_compressed(args.out/(model_name+'_predictions.npz'),keys=np.asarray([json.dumps(k) for k in keys]),**{k:np.stack([r[k] for r in raw_outputs]) for k in ('va','vb','xa','xb','aa','ab','valid')})
                completed.append(model_name);report.update(models_completed=completed,parameters_exactly_unchanged=True,checkpoint_files_stat_unchanged=True)
                del model,before,after,old,new,raw_outputs
                gc.collect();jax.clear_caches()
        if len(rows)!=plan['expected_rows']:raise RuntimeError('Diagnostic row inventory incomplete')
        write_new(args.out/'summary.json',dict(protocol='conditional_sensitivity_summary_v1',groups=summarize(rows),ratio_is_not_a_success_gate=True,selection_sha256=sha(args.out/'selection.json'),scope=plan['interpretation']))
        if source_sha()!=plan['source_sha256']:raise RuntimeError('Diagnostic source changed during execution')
        report.update(status='PASS_READONLY_DIAGNOSTIC',stage='COMPLETE',models_completed=completed,rows_done=len(rows),summary_sha256=sha(args.out/'summary.json'),scientific_method_success_claimed=False)
    except BaseException as error:report.update(status='FAILED_PRESERVED',stage='FAILED',error=type(error).__name__+': '+str(error),models_completed=completed);raise
    finally:stop.set();thread.join(timeout=20);lock.close()
    print(json.dumps(dict(status='PASS_READONLY_DIAGNOSTIC',report=str(args.out/'report.json'),summary=str(args.out/'summary.json'))))


def main():
    p=argparse.ArgumentParser(description=__doc__);m=p.add_mutually_exclusive_group();m.add_argument('--run',action='store_true');m.add_argument('--freeze',action='store_true')
    p.add_argument('--pack',type=Path,default=DEFAULT_PACK);p.add_argument('--out',type=Path);p.add_argument('--selection-file',type=Path);p.add_argument('--device',type=int,default=7);p.add_argument('--models',default='b0,ctrl,v2');p.add_argument('--kinds',default='arm,object,motion');p.add_argument('--times',default='0.5,0.9,0.99');p.add_argument('--anchors',default='0,1');p.add_argument('--per-kind',type=int,default=2);p.add_argument('--draws',type=int,default=1);p.add_argument('--seed',type=int,default=91026);p.add_argument('--epsilon',type=float,default=1e-8);p.add_argument('--near-target-rms',type=float,default=1e-3);p.add_argument('--allow-train-pack',action='store_true');a=p.parse_args()
    a.models=a.models.split(',');a.kinds=a.kinds.split(',');a.times=[float(x) for x in a.times.split(',')];a.anchors=[int(x) for x in a.anchors.split(',')];a.pack=a.pack.resolve()
    if not a.models or len(set(a.models))!=len(a.models) or any(x not in MODEL_SPECS for x in a.models):raise ValueError('Invalid model selection')
    if not a.kinds or len(set(a.kinds))!=len(a.kinds) or any(x not in KIND_SETS for x in a.kinds):raise ValueError('Invalid kind selection')
    if not a.times or any(not math.isfinite(t) or not 0<t<=1 for t in a.times) or len(set(a.times))!=len(a.times):raise ValueError('Invalid fixed time grid')
    if a.per_kind<1 or a.draws<1 or a.epsilon<=0 or a.near_target_rms<0 or not a.anchors or any(x not in (0,1) for x in a.anchors) or len(set(a.anchors))!=len(a.anchors):raise ValueError('Invalid diagnostic contract')
    a.out=(a.out or ROOT/'validation/loss_common_input_20261026/conditional_sensitivity'/dt.datetime.now(dt.timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ')).resolve()
    if not a.out.is_relative_to(ROOT/'validation/loss_common_input_20261026'):raise ValueError('Artifacts must stay in diagnostic validation root')
    plan=make_plan(a)
    if a.selection_file:
        frozen=json.loads(a.selection_file.read_text())
        if {k:v for k,v in frozen.items() if k!='created_utc'}!={k:v for k,v in plan.items() if k!='created_utc'}:
            raise ValueError('Frozen selection differs from current pack/source/grid/model contract')
        plan=frozen
    if not a.run and not a.freeze:print(json.dumps(plan,indent=2));return
    if plan['status']!='PLAN_READY':raise RuntimeError('Validation pack is not ready')
    if a.out.exists():raise FileExistsError('Preserve prior diagnostic and use a new output directory')
    if a.freeze:a.out.mkdir(parents=True);write_new(a.out/'selection.json',plan);print(json.dumps(dict(status='SELECTION_FROZEN',path=str(a.out/'selection.json'))));return
    run(a,plan)

if __name__=='__main__':main()
