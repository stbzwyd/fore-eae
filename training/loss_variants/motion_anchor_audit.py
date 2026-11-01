"""CPU read-only motion fork/anchor audit; no shifted counterfactual actions.

Frame r is the observation/state row. At observation r the first target is
qpos[r+1], so a first changed state row d is action index k=d-1. An H-window
contains that target exactly when its observation anchor is in [k-H+1,k].
"""
from __future__ import annotations
import argparse
import collections
import datetime as dt
import hashlib
import importlib.util
import json
from pathlib import Path
import numpy as np

ROOT=Path(__file__).resolve().parents[2]
DEFAULT_DATA=ROOT/'training/cf_demos/motion_push_collection_v2_20261026T071319Z'
DEFAULT_NORM=ROOT/'training/loss_variants/packs/same_start_train_20261026_v1/norm_stats.json'
RAW_TOLS=(0.,1e-7,1e-6,1e-5,1e-4,1e-3,.01,.05,.1)
NORM_TOLS=(0.,1e-6,1e-4,1e-3,.01,.05,.1)
JOINTS=tuple(i for i in range(14) if i not in (6,13))
REQUIRED_ARRAYS=('qpos','physical_arm_qpos','physical_arm_qvel','ee','closed','object_names','object_poses','target_contact','shot_frames','head','left','right')

def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda:f.read(8*1024*1024),b''):h.update(b)
    return h.hexdigest()
def read(path):return json.loads(Path(path).read_text())
def require(value,message):
    if not value:raise ValueError(message)
def first(mask):
    ids=np.flatnonzero(mask);return int(ids[0]) if len(ids) else None
def prefix_length(equal):
    at=first(~np.asarray(equal,bool));return len(equal) if at is None else at
def frame_equal(a,b,atol=0.):
    n=min(len(a),len(b));a,b=np.asarray(a[:n]),np.asarray(b[:n])
    require(a.shape==b.shape,'Per-frame shapes differ')
    if np.issubdtype(a.dtype,np.number):
        require(np.all(np.isfinite(a)) and np.all(np.isfinite(b)),'Non-finite trace')
        same=np.abs(a.astype(np.float64)-b.astype(np.float64))<=atol
    else:same=a==b
    return np.all(same,axis=tuple(range(1,same.ndim)))
def pose_equal(a,b,atol=1e-6):
    a,b=np.asarray(a),np.asarray(b);n=min(len(a),len(b));a,b=a[:n],b[:n]
    pos=np.max(np.abs(a[...,:3]-b[...,:3]),axis=-1)
    quat=np.minimum(np.max(np.abs(a[...,3:]-b[...,3:]),axis=-1),np.max(np.abs(a[...,3:]+b[...,3:]),axis=-1))
    same=(pos<=atol)&(quat<=atol)
    return np.all(same,axis=tuple(range(1,same.ndim)))
def first_sustained(mask,length=3):
    mask=np.asarray(mask,bool)
    return first(np.convolve(mask.astype(int),np.ones(length,int),mode='valid')==length) if len(mask)>=length else None
def anchors_containing_action(action_index,horizon,matching_frames):
    if action_index is None:return []
    require(action_index>=0 and horizon>0,'Invalid action/horizon')
    return [r for r in range(max(0,action_index-horizon+1),action_index+1) if r<len(matching_frames) and matching_frames[r]]
def norm_gap(a,b,norm):
    q=np.asarray(norm['norm_stats']['actions']['q99'])-np.asarray(norm['norm_stats']['actions']['q01'])
    require(q.shape==(14,),'Expected B0 norm14')
    return (np.asarray(a,dtype=np.float64)-np.asarray(b,dtype=np.float64))*2/(q+1e-6)
def summary(values):
    values=[x for x in values if x is not None]
    return dict(count=len(values),quantiles=dict(zip(('min','q25','median','q75','max'),map(float,np.quantile(values,[0,.25,.5,.75,1]))))) if values else dict(count=0,quantiles={})
def fork_record(magnitudes,tol,horizon,matching,recorded,full):
    d=first(magnitudes>tol);k=d-1 if d is not None else None
    require(d is None or d>0,'Paired initial control state differs')
    return dict(state_row=d,action_index=k,first_three_consecutive_state_row=first_sustained(magnitudes>tol),
                legal_policy_observation_anchors=anchors_containing_action(k,horizon,matching),
                legal_observation_and_recorded_physical_anchors=anchors_containing_action(k,horizon,matching&recorded),
                certified_full_initial_state_anchors=anchors_containing_action(k,horizon,matching&full))

def audit(dataset=DEFAULT_DATA,norm_path=DEFAULT_NORM,horizon=50,progress=None):
    dataset=Path(dataset).resolve();norm_path=Path(norm_path).resolve();manifest=read(dataset/'sha256_manifest.json')
    sources={}
    for name in ('state.npy','images.npy','segments.json','summary.json'):
        p=dataset/name;actual=sha(p);require(actual==manifest['files'][name]['sha256'],'Collection SHA mismatch '+name)
        sources[str(p)]=dict(bytes=p.stat().st_size,sha256=actual)
    segments=read(dataset/'segments.json');packed_state=np.load(dataset/'state.npy',mmap_mode='r');groups=collections.defaultdict(list)
    for segment in segments:groups[segment['pair_id']].append(segment)
    expected={row['path']:row['receipt_sha256'] for row in read(dataset/'summary.json')['sources'] if row['kind']=='motion_pair'}
    spec=importlib.util.spec_from_file_location('motion_generator_readonly_audit',ROOT/'eval/cf_motion_expert_push_v2.py');generator=importlib.util.module_from_spec(spec);spec.loader.exec_module(generator)
    norm=read(norm_path);rows=[]
    for count,(pair_id,items) in enumerate(sorted(groups.items()),1):
        require(len(items)==2,'Expected exactly two motion branches')
        sm={item['variant']:item for item in items};sa,sb=sm['motion_true'],sm['motion_alternative'];receipt=Path(sa['source']);rh=sha(receipt)
        require(rh==expected[str(receipt)] and sb['source']==str(receipt),'Raw receipt identity differs')
        raw=read(receipt);require(raw['pair_valid'] and raw['simulation_verified'] and raw['independent_reset_replay'],'Not a verified positive pair')
        starts=generator.compare_starts(raw['branches']['true']['initial_state'],raw['branches']['alternative']['initial_state'],raw['start_comparison']['tolerances'])
        require(starts['passed'],'Full initial states do not match')
        arrays=[];artifacts=[]
        for name,segment in [('true',sa),('alternative',sb)]:
            ar=raw['branches'][name]['artifact'];p=Path(ar['path']);ah=sha(p);require(ah==ar['sha256']==segment['artifact_sha256'],'Raw artifact SHA differs')
            with np.load(p,allow_pickle=False) as z:
                require(set(REQUIRED_ARRAYS)<=set(z.files),'Missing trace arrays')
                arrays.append({key:z[key] for key in REQUIRED_ARRAYS})
            a=arrays[-1];require(np.array_equal(packed_state[segment['lo']:segment['hi']],a['qpos']),'Packed state differs from full raw trace')
            require(np.array_equal(a['shot_frames'],np.arange(len(a['qpos']))),'Trace time indexing changed')
            artifacts.append(dict(path=str(p),sha256=ah,frames=len(a['qpos'])))
        a,b=arrays;n=min(len(a['qpos']),len(b['qpos']));require(np.array_equal(a['object_names'],b['object_names']),'Object ordering differs')
        eq={key:frame_equal(a[key],b[key]) for key in ('qpos','physical_arm_qpos','physical_arm_qvel','ee','closed','object_poses','target_contact','head','left','right')}
        rgb=eq['head']&eq['left']&eq['right'];policy=eq['qpos']&rgb
        phys=frame_equal(a['physical_arm_qpos'],b['physical_arm_qpos'],1e-6)&frame_equal(a['physical_arm_qvel'],b['physical_arm_qvel'],1e-6)&pose_equal(a['ee'],b['ee'])&pose_equal(a['object_poses'],b['object_poses'])&eq['closed']&eq['target_contact']
        full=np.zeros(n,bool);full[0]=True # Only receipts retain full entity qpos/qvel/object velocities.
        delta=np.abs(a['qpos'][:n].astype(np.float64)-b['qpos'][:n].astype(np.float64));normalized=np.abs(norm_gap(a['qpos'][:n],b['qpos'][:n],norm))
        magnitudes=dict(raw_max14=delta.max(axis=1),raw_max_joint12=delta[:,JOINTS].max(axis=1),raw_max_gripper2=delta[:,(6,13)].max(axis=1),normalized_max14=normalized.max(axis=1),normalized_rms14=np.sqrt(np.mean(normalized**2,axis=1)))
        forks={key:{str(tol):fork_record(values,tol,horizon,policy,phys,full) for tol in (NORM_TOLS if key.startswith('normalized') else RAW_TOLS)} for key,values in magnitudes.items()}
        frame=raw['true']['frames'][0];side=('left','right').index(frame['arm']);target=list(a['object_names']).index(frame['obj']);grip=6 if side==0 else 13
        events=dict(gripper_command_gap_gt_005_state_row=first(delta[:,grip]>.05),closed_flag_difference_state_row=first(a['closed'][:n,side]!=b['closed'][:n,side]),target_contact_difference_state_row=first(a['target_contact'][:n,side,target]!=b['target_contact'][:n,side,target]),true_first_target_contact_state_row=first(a['target_contact'][:,side,target]),alternative_first_target_contact_state_row=first(b['target_contact'][:,side,target]))
        ordinary={}
        for label,d in [('first_14d_gt_1e6',forks['raw_max14']['1e-06']['state_row']),('gripper_gap_gt_005',events['gripper_command_gap_gt_005_state_row']),('closed_flag_difference',events['closed_flag_difference_state_row'])]:
            # Own-branch positives need only their own observation, never an equal sibling state.
            ordinary[label]={name:dict(real_frames=len(z['qpos']),anchors_containing_fork=list(range(max(0,d-horizon),min(d,len(z['qpos'])-1))) if d is not None else [],count=(min(d,len(z['qpos'])-1)-max(0,d-horizon)) if d is not None else 0) for name,z in [('true',a),('alternative',b)]}
        row=dict(pair_id=pair_id,task=raw['task'],episode=raw['episode'],seed=raw['seed'],receipt=str(receipt),receipt_sha256=rh,artifacts=artifacts,common_aligned_frames=n,
            exact_common_prefix_frames={key:prefix_length(value) for key,value in eq.items()},policy_observation_equal_frames=np.flatnonzero(policy).tolist(),recorded_physical_tolerance_equal_frames=np.flatnonzero(phys).tolist(),policy_and_recorded_physical_equal_frames=np.flatnonzero(policy&phys).tolist(),full_physical_state_available_frames=[0],
            forks=forks,events=events,first50_differences=dict(max_joint12=float(delta[1:horizon+1,JOINTS].max()),max_gripper2=float(delta[1:horizon+1][:,(6,13)].max()),normalized_14d_sum_squared=float(np.square(normalized[1:horizon+1]).sum()),normalized_14d_joint_sum_squared=float(np.square(normalized[1:horizon+1][:,JOINTS]).sum())),ordinary_own_branch_fork_coverage=ordinary)
        rows.append(row)
        if progress:progress(dict(completed=count,total=len(groups),pair_id=pair_id))
    out=dict(protocol='motion_full14_state_anchor_audit_v1',created_utc=dt.datetime.now(dt.timezone.utc).isoformat(),horizon=horizon,implementation_sha256=sha(__file__),dataset=str(dataset),norm_sha256=sha(norm_path),source_files=sources,pairs=len(rows),rows=rows,
        frame_convention='qpos/state row r is observation r. Target at zero-based action index k is qpos[k+1]. A fork at state row d has k=d-1. H targets from anchor r are qpos[r+1:r+H+1], valid only while actually recorded.',
        full_state_limit='Full entity qpos/qvel and object velocities retained only in initial_state receipts. Later NPZ rows cannot certify full physical-state identity even when recorded arrays/RGB match.',
        semantic_limit='First 14D difference is numerical/planner-path divergence, not automatically jitter or a semantic fork. Gripper/closed/contact events are reported separately; no causal attribution inferred.',old_files_modified=False,gpu_used=False)
    agg={}
    for family in rows[0]['forks']:
        agg[family]={}
        for tol in rows[0]['forks'][family]:
            selected=[r['forks'][family][tol] for r in rows]
            agg[family][tol]=dict(first_state_row=summary([r['state_row'] for r in selected]),state_row_counts=dict(collections.Counter(str(r['state_row']) for r in selected)),pairs_with_fork_in_start_H=sum(r['state_row'] is not None and 1<=r['state_row']<=horizon for r in selected),pairs_with_policy_anchor=sum(bool(r['legal_policy_observation_anchors']) for r in selected),pairs_with_recorded_physical_anchor=sum(bool(r['legal_observation_and_recorded_physical_anchors']) for r in selected),pairs_with_certified_full_start_anchor=sum(bool(r['certified_full_initial_state_anchors']) for r in selected),total_policy_anchors=sum(len(r['legal_policy_observation_anchors']) for r in selected),total_recorded_anchors=sum(len(r['legal_observation_and_recorded_physical_anchors']) for r in selected),total_certified_full_start_anchors=sum(len(r['certified_full_initial_state_anchors']) for r in selected))
    out['aggregate_forks']=agg
    out['common_observation_summary']=dict(policy_equal_frames_per_pair=summary([len(r['policy_observation_equal_frames']) for r in rows]),policy_and_recorded_physical_equal_frames_per_pair=summary([len(r['policy_and_recorded_physical_equal_frames']) for r in rows]),exact_prefix_frames_by_array={key:dict(collections.Counter(str(r['exact_common_prefix_frames'][key]) for r in rows)) for key in rows[0]['exact_common_prefix_frames']})
    out['events_summary']={key:dict(first_state_row=summary([r['events'][key] for r in rows]),pairs_event_within_start_H=sum(r['events'][key] is not None and 1<=r['events'][key]<=horizon for r in rows)) for key in rows[0]['events']}
    out['first50_summary']={key:summary([r['first50_differences'][key] for r in rows]) for key in rows[0]['first50_differences']}
    return out

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--dataset',type=Path,default=DEFAULT_DATA);p.add_argument('--norm',type=Path,default=DEFAULT_NORM);p.add_argument('--out',type=Path,required=True);p.add_argument('--horizon',type=int,default=50);args=p.parse_args()
    require(not args.out.exists(),'Preserve existing audit; use a new output file');args.out.parent.mkdir(parents=True,exist_ok=True)
    def progress(x):print(json.dumps(x),flush=True)
    out=audit(args.dataset,args.norm,args.horizon,progress);args.out.write_text(json.dumps(out,indent=2)+'\n');print(json.dumps(dict(out=str(args.out),pairs=out['pairs'],common=out['common_observation_summary'],raw_fork=out['aggregate_forks']['raw_max14']['1e-06']),indent=2))
if __name__=='__main__':main()
