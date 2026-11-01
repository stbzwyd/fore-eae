"""Expanded read-only validation diagnostic; default PLAN uses no model/GPU.

This is a NEW post-pilot exploratory protocol. The frozen six-pair v1 and its
results are not changed. All pure true-vs-arm/object/motion pairs are retained;
other pairs are mixed and are never pooled into a primary instruction type.
No sensitivity ratio threshold, optimizer update, or rollout claim is allowed.
"""
from __future__ import annotations
import argparse
import collections
import datetime as dt
import gc
import hashlib
import json
import math
import os
from pathlib import Path
import sys
import time

import conditional_sensitivity as pilot

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
PROTOCOL='conditional_sensitivity_full_validation_v1'
PACK=HERE/'packs/same_start_validation_with_motion_20261026_v1'
CHECKPOINTS=ROOT/'checkpoints/pi05_aloha_full_base'
MODEL_SPECS={
    'b0':dict(pilot.MODEL_SPECS['b0'],family='b0',e0_run='e0h20_b0_dev8'),
    'ctrl42':dict(variant='check',checkpoint=str(CHECKPOINTS/'s3B_ctrl_5k_g8/5000'),family='ctrl',e0_run='e0h20_s3ctrl_dev8'),
    'v2_42':dict(variant='check',checkpoint=str(CHECKPOINTS/'s3B_ep0_29_5k_g8/5000'),family='cf',e0_run='e0h20_s3v2_dev8'),
    'v2_43':dict(variant='check',checkpoint=str(CHECKPOINTS/'g4_v2_s43/5000'),family='cf',e0_run='e0_g4v2s43_dev8'),
    'cknce42':dict(variant='check',checkpoint=str(CHECKPOINTS/'g4_v2cknce_s42/5000'),family='cf',e0_run='e0_g4v2cknces42_dev8'),
    'ctrlpcc42':dict(variant='check',checkpoint=str(CHECKPOINTS/'g4_ctrlpcc_ns03_s42/5000'),family='ctrl',e0_run='e0_g4ctrlpccns03s42_dev8'),
    'v2pcc42':dict(variant='check',checkpoint=str(CHECKPOINTS/'g4_v2pcc_ns03_s42/5000'),family='cf',e0_run='e0_g4v2pccns03s42_dev8'),
    'v2pcc43':dict(variant='check',checkpoint=str(CHECKPOINTS/'g4_v2pcc_ns03_s43/5000'),family='cf',e0_run='e0_g4v2pccns03s43_dev8'),
}
CONTRASTS=[('v2_42','ctrl42'),('cknce42','v2_42'),('ctrlpcc42','ctrl42'),('v2pcc42','v2_42'),('v2pcc43','v2_43')]
EXTRA_COVERAGE={'ctrl43':'e0_g4ctrls43_dev8','ctrlpcc43':'e0_g4ctrlpccns03s43_dev8'}


def now():return dt.datetime.now(dt.timezone.utc).isoformat()
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def write_new(path,value):
    with Path(path).open('x') as stream:json.dump(value,stream,indent=2,allow_nan=False);stream.write('\n')
def source_sha():return dict(pilot.source_sha(),**{str((HERE/name).relative_to(ROOT)):sha(HERE/name) for name in ('conditional_sensitivity_full_validation.py','conditional_sensitivity_full_analysis.py')})


def select_all_cases(metadata):
    result=[]
    for index,pair in enumerate(metadata['pairs']):
        group=metadata['groups'][pair['group_index']]
        kind=next((kind for kind,values in pilot.KIND_SETS.items() if set(pair['kind'].split('|'))==values),'mixed')
        result.append(dict(pair_index=index,kind=kind,pair_subtype=pair['kind'],task=group['task'],seed=group['actual_seed'],episode=group['episode'],group_id=group['group_id'],physical_scope=group['physical_scope'],caption_a=metadata['branches'][pair['branch_a']]['caption'],caption_b=metadata['branches'][pair['branch_b']]['caption']))
    return result


def analysis_contract():
    return dict(
        status='EXPLORATORY_POST_PILOT',primary_time=.99,sensitivity_time=.9,
        primary_panel='common_input',primary_metric='macro_task_scene_direction_alignment',
        direction_alignment='For expert delta RMS>1e-3: cosine(delta_endpoint,delta_expert); zero predicted delta receives 0. Near-zero expert delta is excluded with counts, never selected by model output.',
        aggregation='Average anchors/draws within pair; pairs within private(task,seed); scenes within task; tasks equally. Also report raw pair means. Mixed excluded from arm/object/motion correlation.',
        secondary_metrics=['conditional_sensitivity_ratio','endpoint_correct_mse','assignment_correct','delta_endpoint_projection_gain'],
        e0_metrics={'arm':'expert-followed arm_follow','object':'expert-followed endpoint.nearer','motion':'nontrivial judged motion_follow'},
        unit_of_correlation='one checkpoint/model, at most eight; never pair x model or type x model pseudoreplication',
        correlation_statistics=['Spearman with average ranks for ties','Pearson','leave-one-model-out range (descriptive, not a CI)'],
        incomplete_e0='WAIT_UNIFIED_E0 for full n8; available same-H20 n7 or fewer may be separately labeled exploratory; never fill with A100 silently',
        hardware_sensitivity='An explicitly requested mixed-hardware n8 analysis must be separately labeled hardware sensitivity, never the unified primary table.',
        no_rowwise_join=True,no_rowwise_auroc=True,no_unknown_model_prediction_claim=True,no_pvalues=True,no_causal_loss_success_claim=True,
        dependence='Shared initialization, data, architecture and training family violate independent-model sampling. Correlation is descriptive and may be driven by CF-vs-control separation. Report named within-family contrasts too.',
        distribution_shift='Private seed>=200000 paired demonstrations and official E0 trajectories are different rows/states; mechanism association across checkpoints only.',
        pilot_overlap='Six pairs and their seed91026 predictions were seen in v1; expanded all-pair/model analysis is exploratory, not an independent confirmation. No new outcome-based selection.',
        near_zero_target_rms=1e-3,draws=1,seed=91026,times=[.99,.9])


def e0_template():
    return dict(protocol='full_validation_conditional_e0_rows_v1',created_utc=now(),
        interpretation='Only verified complete raw E0 v1.1 rows. Each row file needs a source receipt; paths may be cached locally but platform is the execution platform.',
        models={name:dict(status='MISSING_UNIFIED_E0',platform='H20',checkpoint=spec['checkpoint'],run=spec['e0_run'],raw_rows=None,raw_rows_sha256=None,complete_proof=None,complete_proof_sha256=None) for name,spec in MODEL_SPECS.items()},
        optional_complete_models_not_in_frozen_eight=EXTRA_COVERAGE)


def make_plan(args):
    manifest=json.loads((args.pack/'manifest.json').read_text())
    if manifest.get('protocol')!='same_start_positive_pairs_v1' or manifest.get('status')!='PASS' or manifest.get('split')!='validation':raise ValueError('Require a verified validation pack')
    meta_path=args.pack/'metadata.json'
    if sha(meta_path)!=manifest['outputs']['metadata.json']['sha256']:raise ValueError('Metadata SHA differs')
    cases=select_all_cases(json.loads(meta_path.read_text()));counts=dict(collections.Counter(x['kind'] for x in cases))
    if counts!={'arm':24,'object':43,'mixed':22,'motion':11}:raise ValueError('Freeze expected all100 pair inventory explicitly; got '+str(counts))
    missing=[name for name,spec in MODEL_SPECS.items() if not (Path(spec['checkpoint'])/'params').is_dir()]
    if missing:raise FileNotFoundError('No silent model drop; missing checkpoints '+str(missing))
    return dict(protocol=PROTOCOL,created_utc=now(),status='PLAN_READY',gpu_used=False,writes=False,inference_only=True,optimizer_updates=0,checkpoint_writes=0,
        pack=str(args.pack),pack_manifest_sha256=sha(args.pack/'manifest.json'),pack_split='validation',pack_holdout_caveat=manifest.get('holdout_caveat'),
        cases=cases,case_counts=counts,models=MODEL_SPECS,model_order=list(MODEL_SPECS),times=[.99,.9],anchors=[0,1],panels=['common_input','own_input'],draws=1,seed=91026,
        epsilon=1e-8,near_target_rms_epsilon=1e-3,real_dims=14,expected_rows=len(cases)*2*3*len(MODEL_SPECS),expected_primary_type_rows=78*2*3*len(MODEL_SPECS),
        noise_contract='Fixed Gaussian SeedSequence([91026,pair_index,draw,9187]), same across checkpoints,times,anchors,panels. Exactly one draw; no seed shopping.',
        analysis_contract=analysis_contract(),source_sha256=source_sha(),whole_model_scene_holdout_claimed=False,ratio_is_not_a_success_gate=True,
        estimated_gpu_memory_mib=[30000,42000],estimated_minutes=[45,100],estimate_basis='v1 four models216 rows269s peak38881MiB; conservative row-linear extrapolation100min, load/compile amortization may be faster. First model timing updates estimate.')


def enriched_metrics(*args,**kwargs):
    row=pilot.condition_metrics(*args,**kwargs)
    row['direction_alignment_score']=None if row['near_zero_target_separation'] else (row['delta_endpoint_direction_cosine'] if row['delta_endpoint_direction_cosine'] is not None else 0.)
    row['correct_endpoint_relative_mse']=None if row['near_zero_target_separation'] else row['endpoint_correct_mse']/row['expert_delta_rms']**2
    return row


def aggregate(rows):
    """Bounded direction score with zero response retained; no model-count inflation."""
    import numpy as np
    groups={}
    for row in rows:groups.setdefault((row['model'],row['kind'],row['time'],row['panel']),[]).append(row)
    output=[]
    names=('direction_alignment_score','conditional_sensitivity_ratio','endpoint_correct_mse','assignment_correct','delta_endpoint_projection_gain','correct_endpoint_relative_mse')
    for (model,kind,t,panel),items in sorted(groups.items()):
        values={}
        for name in names:
            pairs={}
            for r in items:
                if r[name] is not None:pairs.setdefault((r['task'],r['seed'],r['pair_index']),[]).append(r[name])
            scenes={}
            for (task,seed,_),v in pairs.items():scenes.setdefault((task,seed),[]).append(float(np.mean(v)))
            tasks={}
            for (task,_),v in scenes.items():tasks.setdefault(task,[]).append(float(np.mean(v)))
            values[name]=dict(macro_task_scene_mean=float(np.mean([np.mean(v) for v in tasks.values()])) if tasks else None,pair_mean=float(np.mean([np.mean(v) for v in pairs.values()])) if pairs else None,pairs=len(pairs),scenes=len(scenes),tasks=len(tasks))
        output.append(dict(model=model,kind=kind,time=t,panel=panel,row_count=len(items),pair_count=len({x['pair_index'] for x in items}),near_zero_target_fraction=float(np.mean([x['near_zero_target_separation'] for x in items])),zero_response_fraction=float(np.mean([x['delta_velocity_l2']<=1e-8 for x in items])),off_training_gate_fraction=float(np.mean([not x['training_common_gate_eligible'] for x in items])),metrics=values))
    return output


def run(args,plan):
    import real_policy_probe as probe
    import fcntl
    lock=(ROOT/'validation/loss_common_input_20261026'/f'gpu{args.device}_probe.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    initial=probe.require_idle_gpu(args.device)
    os.environ.update(CUDA_VISIBLE_DEVICES=str(args.device),JAX_PLATFORMS='cuda',XLA_PYTHON_CLIENT_PREALLOCATE='false',XLA_PYTHON_CLIENT_ALLOCATOR='platform',PYTHONDONTWRITEBYTECODE='1',OMP_NUM_THREADS='4',OPENBLAS_NUM_THREADS='1',HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1')
    selected={name:MODEL_SPECS[name] for name in args.model_subset};expected_rows=len(plan['cases'])*len(plan['times'])*(len(plan['anchors'])+1)*len(selected)*plan['draws']
    args.out.mkdir(parents=True);write_new(args.out/'selection.json',plan);write_new(args.out/'e0_rows_template.json',e0_template());write_new(args.out/'execution.json',dict(protocol=PROTOCOL,global_selection_sha256=sha(args.out/'selection.json'),models=list(selected),device=args.device,expected_rows=expected_rows,inference_only=True,optimizer_steps=0))
    report=probe.Reporter(args.out);report.update(protocol=PROTOCOL,status='RUNNING',stage='IMPORTING',source_sha256=plan['source_sha256'],initial_gpu_snapshot=initial,inference_only=True,optimizer_steps=0,checkpoint_writes=0,rows_done=0,expected_rows=expected_rows,global_expected_rows=plan['expected_rows'],selected_models=list(selected))
    stop,thread=probe.start_memory_sampler(args,report);rows=[];completed=[];started=time.monotonic()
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
        _,base_cfg=eae_config.build_config(variant='base',exp_name='readonly_full_validation_conditional',fsdp_devices=1)
        data_cfg=base_cfg.data.create(base_cfg.assets_dirs,base_cfg.model)
        if base_cfg.data.adapt_to_pi is not False or base_cfg.data.use_delta_joint_actions is not True:raise RuntimeError('Original transform factory differs')
        norm=Path(base_cfg.assets_dirs)/data_cfg.asset_id/'norm_stats.json'
        if sha(norm)!=sha(args.pack/'norm_stats.json'):raise RuntimeError('B0/pack normalization differs')
        stream=PairStream(args.pack,data_cfg,1,plan['seed'],None,args.out/'input_trace');batches={}
        for case in plan['cases']:
            index=case['pair_index'];stream.order=np.array([index]);stream.cursor=0;stream.epoch=0
            oa,aa,ob,ab,valid=stream.next();assert_shared_inputs(oa,ob)
            expected=stream.dataset.normalized_pair_for_audit(index)
            if max(float(np.max(np.abs(np.asarray(aa[0])-expected['actions'][0]))),float(np.max(np.abs(np.asarray(ab[0])-expected['actions'][1]))))>1e-5:raise RuntimeError('Independent original action normalization mismatch')
            oa,ob=coupled_observations(oa,ob,jax.random.key(plan['seed']),train=False);batches[index]=(oa,aa,ob,ab,valid)
        stream.trace.close();report.update(stage='INPUTS_VERIFIED',case_count=len(batches),local_artifacts=artifacts)
        @nnx.jit
        def forward(model,oa,ob,xa,xb,t):return predict_velocity(model,oa,xa,t),predict_velocity(model,ob,xb,t)
        with (args.out/'rows.jsonl').open('x',buffering=1) as rowfile:
            for model_name,spec in selected.items():
                model_started=time.monotonic();checkpoint=Path(spec['checkpoint']);stats=probe.stat_tree(checkpoint)
                _,cfg=eae_config.build_config(variant=spec['variant'],exp_name='readonly_full_validation_conditional',fsdp_devices=1)
                if sha(checkpoint/'assets'/data_cfg.asset_id/'norm_stats.json')!=sha(norm):raise RuntimeError('Model checkpoint normalization differs: '+model_name)
                report.update(stage='LOADING_MODEL',current_model=model_name)
                model=cfg.model.load(base.restore_params(checkpoint/'params',dtype=jnp.float32));model.eval();before=nnx.state(model,nnx.Param);raw=[]
                forward_started=time.monotonic()
                for case in plan['cases']:
                    index=case['pair_index'];oa,aa,ob,ab,valid=batches[index]
                    for draw in range(plan['draws']):
                        noise=np.random.default_rng(np.random.SeedSequence([plan['seed'],index,draw,9187])).standard_normal(aa.shape).astype(np.float32)
                        for t in plan['times']:
                            own_a=t*noise+(1-t)*np.asarray(aa);own_b=t*noise+(1-t)*np.asarray(ab)
                            for panel in plan['panels']:
                                for anchor in (plan['anchors'] if panel=='common_input' else [None]):
                                    common=own_a if anchor==0 else own_b;xa,xb=(common,common) if panel=='common_input' else (own_a,own_b)
                                    va,vb=forward(model,oa,ob,jnp.asarray(xa),jnp.asarray(xb),jnp.asarray([t],jnp.float32));jax.block_until_ready(va);va,vb=np.asarray(va),np.asarray(vb)
                                    metrics=enriched_metrics(va[0],vb[0],xa[0],xb[0],np.asarray(aa[0]),np.asarray(ab[0]),np.asarray(valid[0]),t,panel=panel)
                                    row=dict(model=model_name,**case,time=t,anchor=anchor,panel=panel,draw=draw,**metrics);rowfile.write(json.dumps(row,allow_nan=False)+'\n');rowfile.flush();os.fsync(rowfile.fileno());rows.append(row)
                                    raw.append(dict(key=[index,t,anchor,panel,draw],va=va[0],vb=vb[0],xa=xa[0],xb=xb[0],aa=np.asarray(aa[0]),ab=np.asarray(ab[0]),valid=np.asarray(valid[0])))
                                    report.update(stage='FORWARD_DIAGNOSTICS',current_model=model_name,rows_done=len(rows),elapsed_seconds=time.monotonic()-started)
                forward_seconds=time.monotonic()-forward_started
                after=nnx.state(model,nnx.Param);old,new=before.flat_state(),after.flat_state()
                if set(old)!=set(new) or not all(bool(jnp.all(v.value==new[k].value)) for k,v in old.items()) or stats!=probe.stat_tree(checkpoint):raise RuntimeError('Read-only model/checkpoint invariant failed')
                np.savez_compressed(args.out/(model_name+'_predictions.npz'),keys=np.asarray([json.dumps(r['key']) for r in raw]),**{k:np.stack([r[k] for r in raw]) for k in ('va','vb','xa','xb','aa','ab','valid')})
                completed.append(model_name);elapsed=time.monotonic()-started
                report.update(models_completed=completed,parameters_exactly_unchanged=True,checkpoint_files_stat_unchanged=True,last_model_total_seconds=time.monotonic()-model_started,last_model_forward_seconds=forward_seconds,last_model_rows=len(raw),estimated_remaining_seconds=(elapsed/len(completed))*(len(selected)-len(completed)))
                del model,before,after,old,new,raw;gc.collect();jax.clear_caches()
        if len(rows)!=expected_rows:raise RuntimeError('Incomplete diagnostic shard row inventory')
        write_new(args.out/'summary.json',dict(protocol=PROTOCOL,groups=aggregate(rows),analysis_contract=plan['analysis_contract'],source_sha256=plan['source_sha256'],selection_sha256=sha(args.out/'selection.json'),e0_status='WAIT_UNIFIED_E0'))
        if source_sha()!=plan['source_sha256']:raise RuntimeError('Source changed during diagnostic')
        report.update(status='PASS_READONLY_SHARD',stage='COMPLETE',rows_done=len(rows),models_completed=completed,elapsed_seconds=time.monotonic()-started,summary_sha256=sha(args.out/'summary.json'),scientific_method_success_claimed=False,e0_status='WAIT_UNIFIED_E0')
    except BaseException as error:report.update(status='FAILED_PRESERVED',stage='FAILED',error=type(error).__name__+': '+str(error),models_completed=completed);raise
    finally:stop.set();thread.join(timeout=20);lock.close()
    print(json.dumps(dict(status='PASS_READONLY_SHARD',report=str(args.out/'report.json'))))


def main():
    p=argparse.ArgumentParser(description=__doc__);mode=p.add_mutually_exclusive_group();mode.add_argument('--freeze',action='store_true');mode.add_argument('--run',action='store_true')
    p.add_argument('--pack',type=Path,default=PACK);p.add_argument('--out',type=Path);p.add_argument('--device',type=int,default=7);p.add_argument('--selection-file',type=Path);p.add_argument('--model-subset')
    a=p.parse_args();a.pack=a.pack.resolve();a.out=(a.out or ROOT/'validation/loss_common_input_20261026/full_validation_conditional'/dt.datetime.now(dt.timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ')).resolve()
    if not a.out.is_relative_to(ROOT/'validation/loss_common_input_20261026'):raise ValueError('Keep all new artifacts in diagnostic root')
    a.model_subset=list(MODEL_SPECS) if a.model_subset is None else a.model_subset.split(',')
    if not a.model_subset or len(set(a.model_subset))!=len(a.model_subset) or any(x not in MODEL_SPECS for x in a.model_subset):raise ValueError('Invalid explicit model subset')
    if a.freeze and a.model_subset!=list(MODEL_SPECS):raise ValueError('Freeze the GLOBAL eight-model selection; shard only at execution')
    if a.run and a.selection_file is None:raise ValueError('Read-only execution requires --selection-file from the GLOBAL freeze')
    plan=make_plan(a)
    if a.selection_file:
        frozen=json.loads(a.selection_file.read_text())
        if {k:v for k,v in frozen.items() if k!='created_utc'}!={k:v for k,v in plan.items() if k!='created_utc'}:raise ValueError('Frozen source/selection/model/grid contract differs')
        plan=frozen
    if not a.freeze and not a.run:print(json.dumps(plan,indent=2));return
    if a.out.exists():raise FileExistsError('Preserve previous artifact and select a new output')
    if a.freeze:a.out.mkdir(parents=True);write_new(a.out/'selection.json',plan);write_new(a.out/'e0_rows_template.json',e0_template());print(json.dumps(dict(status='SELECTION_FROZEN',path=str(a.out/'selection.json'))));return
    run(a,plan)


if __name__=='__main__':main()
