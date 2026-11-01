"""Build a NEW, self-contained same-start positive-action pair pack.

No legacy loader/model/queue writes. Only group-start observations are used;
actions are each branch's real qpos[1:H+1], never shifted sibling suffixes.
Default split is private episode0-19; all branches of an actual(task,seed)scene
must have the same split. Full-source integrity hashing is the default.
"""
from __future__ import annotations
import argparse
import collections
import datetime as dt
import hashlib
import itertools
import json
import os
from pathlib import Path
import sys
import time

import numpy as np

ROOT=Path(__file__).resolve().parents[2]
PROTOCOL='same_start_positive_pairs_v1'
CAMERAS=('cam_high','cam_left_wrist','cam_right_wrist')
FILES=('images.npy','state.npy','segments.json','summary.json')
DEFAULT_NORM=ROOT.parent/'20261019_pi05_control_confirmation/assets/official_training/pi05_aloha_full_base/fore/robotwin2_clean50x50_official_pi05/norm_stats.json'
DEFAULT_BASE=ROOT/'training/cf_demos/dev8_ep0_29'
DEFAULT_MOTION=ROOT/'training/cf_demos/motion_push_collection_v2_20261026T071319Z'
DEFAULT_BASE_DESCRIPTOR=ROOT/'transfers/h20_training_public_20261026/data_descriptors/cf_base_dev8_ep0_29_20261026.json'


class ContractError(ValueError):pass

def require(value,message):
    if not value:raise ContractError(message)

def now():return dt.datetime.now(dt.timezone.utc).isoformat()
def read(path):return json.loads(Path(path).read_text())
def stat_id(path):
    s=Path(path).stat();return dict(bytes=s.st_size,mtime_ns=s.st_mtime_ns,inode=s.st_ino)
def sha(path,progress=None):
    h=hashlib.sha256();count=0;last=time.monotonic()
    with Path(path).open('rb') as f:
        for block in iter(lambda:f.read(8*1024*1024),b''):
            h.update(block);count+=len(block)
            if progress and time.monotonic()-last>3:progress(file=str(path),bytes=count);last=time.monotonic()
    return h.hexdigest()
def array_sha(a):return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()
def split_for(episode):
    require(type(episode) is int and 0<=episode<30,'Private episode must be0-29')
    return 'train' if episode<20 else 'validation' if episode<25 else 'test'


def outcome_function():
    # Keep the existing hover rejudgment; row.result alone has one stale false.
    os.environ['CUDA_VISIBLE_DEVICES']='';os.environ['JAX_PLATFORMS']='cpu'
    sys.path.insert(0,str(ROOT/'eval'))
    from cf_expert_report import outcome
    return outcome


def verify_sources(path,descriptor,full,progress):
    path=Path(path).resolve();descriptor=Path(descriptor).resolve();manifest=read(descriptor)
    expected=manifest['files'];proof={};stats={}
    require(set(FILES).issubset(expected),'Source descriptor misses its four data files')
    for name in FILES:
        p=path/name;stats[str(p)]=stat_id(p);item=expected[name]
        size=item.get('bytes',item.get('size'))
        require(p.stat().st_size==size,'Source byte size differs: '+str(p))
        verified=full or name!='images.npy'
        actual=sha(p,progress) if verified else None
        if verified:require(actual==item['sha256'],'Source SHA differs: '+str(p))
        proof[name]=dict(path=str(p),bytes=size,sha256=item['sha256'],full_sha_verified_this_build=verified)
    proof['descriptor']=dict(path=str(descriptor),sha256=sha(descriptor))
    return proof,stats


def original_record(segment,eval_root,cache,outcome):
    path=Path(eval_root)/segment['source']/segment['task']/f"episode{segment['episode']:03d}"/'result.json'
    key=str(path.resolve())
    if key not in cache:
        raw=path.read_bytes();cache[key]=dict(data=json.loads(raw),sha256=hashlib.sha256(raw).hexdigest(),identity=stat_id(path))
    result=cache[key]['data'];matches=[r for r in result.get('rows',[]) if (r['step'],r['variant'])==(segment['step'],segment['variant'])]
    require(len(matches)==1,'Ambiguous/missing source expert row')
    row=matches[0]
    require(result['task']==segment['task'] and result['episode']==segment['episode'],'Source scene mismatch')
    require(row['caption']==segment['caption'],'Source caption mismatch')
    require(outcome(row)=='followed','Every paired positive needs actual expert-followed semantics')
    require(row.get('plan_success') is True,'Paired expert planning was not successful')
    return dict(task=result['task'],episode=result['episode'],seed=result['seed'],
                source_result=str(path.resolve()),source_sha256=cache[key]['sha256'],source_identity=cache[key]['identity'],row=row,physical_scope='recorded_state_observation_match')


def motion_record(segment,cache,expected_receipts):
    path=Path(segment['source']);key=str(path.resolve())
    if key not in cache:
        raw=path.read_bytes();cache[key]=dict(data=json.loads(raw),sha256=hashlib.sha256(raw).hexdigest(),identity=stat_id(path))
    require(expected_receipts.get(key)==cache[key]['sha256'],'Motion raw receipt differs from frozen packed summary')
    result=cache[key]['data']
    require(all(result.get(k) is True for k in ('pair_valid','simulation_verified','independent_reset_replay')),'Motion pair is not independently verified')
    require(result['start_comparison'].get('passed') is True,'Motion physical starts did not match')
    require(result['task']==segment['task'] and result['episode']==segment['episode'] and result['seed']==segment['seed'],'Motion scene identity mismatch')
    branch='true' if segment['variant']=='motion_true' else 'alternative'
    require(result[branch]['caption']==segment['caption'],'Motion source caption differs')
    require(result['branches'][branch]['artifact']['sha256']==segment['artifact_sha256'],'Motion packed/raw artifact SHA differs')
    require(all(result['branches'][branch].get(k) is True for k in ('can_follow','plan_success','semantic_success')),'Motion branch is not a positive')
    return dict(task=result['task'],episode=result['episode'],seed=result['seed'],source_result=str(path.resolve()),source_sha256=cache[key]['sha256'],source_identity=cache[key]['identity'],row=result['branches'][branch],physical_scope='full_initial_physical_state_match_at_recorded_tolerances')


def group_candidates(dataset,eval_root,cache,outcome,motion=False):
    segments=read(Path(dataset)/'segments.json');groups=collections.defaultdict(list)
    expected_receipts={str(Path(row['path']).resolve()):row['receipt_sha256'] for row in read(Path(dataset)/'summary.json').get('sources',[]) if row.get('kind')=='motion_pair'} if motion else {}
    for i,segment in enumerate(segments):groups[segment['group']].append((i,segment))
    rows=[]
    for key,items in sorted(groups.items(),key=lambda item:(item[1][0][1]['task'],item[1][0][1]['episode'],item[1][0][1]['step'],item[0])):
        if len(items)<2:continue
        records=[motion_record(s,cache,expected_receipts) if motion else original_record(s,eval_root,cache,outcome) for _,s in items]
        scene={(r['task'],r['episode'],r['seed']) for r in records}
        require(len(scene)==1,'Group contains multiple physical scenes')
        require(records[0]['seed']>=200000,'Official scene cannot enter private paired training')
        require(len({s['caption'] for _,s in items})==len(items),'Equivalent captions cannot be contradictory pairs')
        if not motion:
            for field in ('start','start_objects'):
                require(all(r['row'].get(field)==records[0]['row'].get(field) for r in records),'Recorded group starts differ: '+field)
        rows.append(dict(group_id=('motion:' if motion else 'legacy:')+key,items=items,records=records,
                         split=split_for(records[0]['episode']),dataset=str(Path(dataset).resolve())))
    return rows


def select_groups(groups,split):
    assignments={}
    for group in groups:
        record=group['records'][0];scene=(record['task'],record['seed'])
        if scene in assignments:require(assignments[scene]==group['split'],'Actual(task,seed)scene crosses splits')
        assignments[scene]=group['split']
    return [g for g in groups if split=='all' or g['split']==split],assignments


def make_chunk(states,segment,horizon):
    n=segment['hi']-segment['lo'];require(n>=2,'Positive segment has no next-state action')
    length=min(horizon,n-1)
    ids=np.minimum(np.arange(1,horizon+1),n-1)+segment['lo']
    # Endpoint hold keeps the old fixed-horizon input convention; validity is
    # false after the last actually recorded next state, including in FM.
    chunk=np.array(states[ids],dtype=np.float32,copy=True)
    valid=np.arange(horizon)<length
    return chunk,valid


def build(*,out,base=DEFAULT_BASE,motion=DEFAULT_MOTION,norm_stats=DEFAULT_NORM,split='train',horizon=50,
          base_descriptor=DEFAULT_BASE_DESCRIPTOR,motion_descriptor=None,full_source_hash=True,eval_root=None,outcome=None):
    out=Path(out).resolve();require(not out.exists(),'Output exists; preserve it and use a new pack directory')
    require(split in ('train','validation','test','all') and horizon>0,'Invalid split/horizon')
    out.mkdir(parents=True);last=[0.0]
    def progress(**extra):
        if time.monotonic()-last[0]<3:return
        last[0]=time.monotonic();(out/'build_heartbeat.json').write_text(json.dumps(dict(status='BUILDING',heartbeat_utc=now(),pid=os.getpid(),**extra),indent=2)+'\n')
    motion=Path(motion).resolve() if motion else None
    specs=[(Path(base).resolve(),Path(base_descriptor).resolve(),False)]
    if motion:specs.append((motion,Path(motion_descriptor or motion/'sha256_manifest.json').resolve(),True))
    proof={};before={};arrays={}
    try:
        for dataset,descriptor,is_motion in specs:
            source,stats=verify_sources(dataset,descriptor,full_source_hash,progress);proof[str(dataset)]=source;before.update(stats)
            state=np.load(dataset/'state.npy',mmap_mode='r',allow_pickle=False);images=np.load(dataset/'images.npy',mmap_mode='r',allow_pickle=False)
            require(state.ndim==2 and state.shape[1]==14 and state.dtype==np.float32,'Source control state must be float32[N,14]')
            require(images.shape==(len(state),3,240,320,3) and images.dtype==np.uint8,'Source camera contract differs')
            arrays[str(dataset)]=(state,images)
        cache={};outcome=outcome or outcome_function();candidates=[]
        for dataset,_,is_motion in specs:candidates+=group_candidates(dataset,eval_root or ROOT/'eval/results',cache,outcome,is_motion)
        selected,scenes=select_groups(candidates,split);require(selected,'No selected same-start positive groups')
        groups=[];branches=[];pairs=[];image_list=[];image_ids={};state_list=[];actions=[];masks=[]
        counts=collections.Counter();task_counts=collections.Counter();seen_results={}
        for gidx,group in enumerate(selected):
            states,images=arrays[group['dataset']];first=group['items'][0][1];state=np.array(states[first['lo']],copy=True);image=np.array(images[first['lo']],copy=True)
            key=(array_sha(state),array_sha(image))
            if key not in image_ids:image_ids[key]=len(image_list);image_list.append(image)
            branch_ids=[]
            for (index,segment),record in zip(group['items'],group['records']):
                require(np.array_equal(states[segment['lo']],state),'Group first control states differ')
                require(np.array_equal(images[segment['lo']],image),'Group first RGB differs')
                chunk,valid=make_chunk(states,segment,horizon);bidx=len(branches);branch_ids.append(bidx)
                meta=dict(source_dataset=group['dataset'],source_segment_index=index,source_group=segment['group'],source_lo=segment['lo'],source_hi=segment['hi'],caption=segment['caption'],kind=segment['kind'],variant=segment['variant'],valid_actions=int(valid.sum()),raw_receipt=record['source_result'],physical_scope=record['physical_scope'],action_raw_sha256=array_sha(chunk),source_start_qpos_sha256=key[0],source_start_rgb_sha256=key[1])
                if segment.get('artifact_sha256'):meta['raw_artifact_sha256']=segment['artifact_sha256']
                branches.append(meta);actions.append(chunk);masks.append(valid)
                source_path=record['source_result'];seen_results[source_path]=dict(sha256=record['source_sha256'],bytes=record['source_identity']['bytes'])
                require(stat_id(source_path)==record['source_identity'],'Raw expert receipt changed during build')
            rec=group['records'][0];state_list.append(state)
            groups.append(dict(group_id=group['group_id'],task=rec['task'],episode=rec['episode'],actual_seed=rec['seed'],step=first['step'],split=group['split'],image_id=image_ids[key],branches=branch_ids,physical_scope=rec['physical_scope']))
            for ai,bi in itertools.combinations(branch_ids,2):
                pair=dict(group_index=gidx,branch_a=ai,branch_b=bi,kind='|'.join(sorted([branches[ai]['kind'],branches[bi]['kind']])),split=group['split'])
                pairs.append(pair);counts[pair['kind']]+=1;task_counts[rec['task']]+=1
        np.save(out/'images.npy',np.stack(image_list));np.save(out/'state.npy',np.stack(state_list));np.save(out/'actions_absolute14.npy',np.stack(actions));np.save(out/'action_valid.npy',np.stack(masks))
        metadata=dict(protocol=PROTOCOL,horizon=horizon,groups=groups,branches=branches,pairs=pairs)
        (out/'metadata.json').write_text(json.dumps(metadata,indent=2)+'\n')
        norm_raw=Path(norm_stats).read_bytes();(out/'norm_stats.json').write_bytes(norm_raw)
        for name,identity in before.items():require(stat_id(name)==identity,'Source changed during pair build: '+name)
        for name,value in seen_results.items():require(sha(name)==value['sha256'],'Raw expert receipt SHA changed during build')
        outputs={name:dict(bytes=(out/name).stat().st_size,sha256=sha(out/name)) for name in ('images.npy','state.npy','actions_absolute14.npy','action_valid.npy','metadata.json','norm_stats.json')}
        manifest=dict(protocol=PROTOCOL,status='PASS',created_utc=now(),builder_sha256=sha(__file__),horizon=horizon,split=split,groups=len(groups),branches=len(branches),pairs=len(pairs),deduplicated_image_observations=len(image_list),pair_kinds=dict(counts),pair_tasks=dict(task_counts),private_scene_split=[dict(task=t,seed=s,split=v) for (t,s),v in sorted(scenes.items())],source_datasets=proof,source_stat_identity=before,source_raw_receipts=seen_results,norm_stats_source=dict(path=str(Path(norm_stats).resolve()),sha256=hashlib.sha256(norm_raw).hexdigest()),outputs=outputs,
          pairing_scope='Only frame0 of real successful branches. Legacy: exact policy observation and recorded start; motion: full physical start match at recorded tolerances.',action_convention='Each branch qpos[1:H+1], absolute control14; gripper6/13 absolute, joints relative to common qpos when transformed.',short_segment_rule='Endpoint-held input only; action_valid false for every unrecorded next state.',visual_rule='Apply visual preprocessing once per common observation, then share it across caption branches.',normalization='Raw API unnormalized. Standard recipe: Aloha adapt_to_pi=False; DeltaActions12joints; B0 quantile; TokenizePrompt; PadStatesAndActions32.',old_files_modified=False,whole_model_scene_holdout_claimed=False,holdout_caveat='Whole-model private-scene holdout additionally requires excluding every heldout scene from ordinary CF FM data and initialization; this sidecar alone does not prove that.')
        (out/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n');(out/'build_heartbeat.json').write_text(json.dumps(dict(status='COMPLETE',heartbeat_utc=now(),pid=os.getpid(),groups=len(groups),pairs=len(pairs)),indent=2)+'\n')
        return manifest
    except BaseException as error:
        (out/'build_heartbeat.json').write_text(json.dumps(dict(status='FAILED_PRESERVED',heartbeat_utc=now(),pid=os.getpid(),error=type(error).__name__+': '+str(error)),indent=2)+'\n');raise


class SameStartPairsDataset:
    """CPU raw pair API. Never runs the legacy random sibling/caption sampler."""
    def __init__(self,path,*,verify=True):
        self.path=Path(path).resolve();self.manifest=read(self.path/'manifest.json')
        require(self.manifest.get('protocol')==PROTOCOL and self.manifest.get('status')=='PASS','Invalid paired pack')
        if verify:
            for name,record in self.manifest['outputs'].items():require((self.path/name).stat().st_size==record['bytes'] and sha(self.path/name)==record['sha256'],'Paired pack SHA mismatch: '+name)
        self.meta=read(self.path/'metadata.json');self.images=np.load(self.path/'images.npy',mmap_mode='r');self.states=np.load(self.path/'state.npy',mmap_mode='r');self.actions=np.load(self.path/'actions_absolute14.npy',mmap_mode='r');self.valid=np.load(self.path/'action_valid.npy',mmap_mode='r');self.norm=read(self.path/'norm_stats.json')
    def __len__(self):return len(self.meta['pairs'])
    def get_meta(self,index):
        pair=self.meta['pairs'][index];group=self.meta['groups'][pair['group_index']]
        return dict(pair_index=index,pair=pair,group=group,branch_a=self.meta['branches'][pair['branch_a']],branch_b=self.meta['branches'][pair['branch_b']],action_valid=np.array(self.valid[[pair['branch_a'],pair['branch_b']]],copy=True))
    def get_raw_pair(self,index):
        pair=self.meta['pairs'][index];group=self.meta['groups'][pair['group_index']];image=self.images[group['image_id']];state=np.array(self.states[pair['group_index']],copy=True)
        shared={f'observation.images.{name}':np.ascontiguousarray(image[c].transpose(2,0,1)) for c,name in enumerate(CAMERAS)}
        shared['observation.state']=state
        def branch(b):return dict(shared,action=np.array(self.actions[b],copy=True),prompt=self.meta['branches'][b]['caption'])
        valid=np.array(self.valid[pair['branch_a']]&self.valid[pair['branch_b']],copy=True)
        return branch(pair['branch_a']),branch(pair['branch_b']),valid
    def normalized_pair_for_audit(self,index):
        """Independent hand calculation ONLY; do not apply this before original transforms."""
        a,b,valid=self.get_raw_pair(index);norm=self.norm.get('norm_stats',self.norm);mask=np.ones(14,np.float32);mask[[6,13]]=0
        def quantile(value,key):
            stats=norm[key];lo=np.asarray(stats['q01'])[:14];hi=np.asarray(stats['q99'])[:14]
            return (value-lo)/(hi-lo+1e-6)*2-1
        state14=quantile(a['observation.state'],'state');actions=[]
        for raw in (a,b):
            delta=raw['action']-mask[None,:]*raw['observation.state'][None,:]
            actions.append(np.pad(quantile(delta,'actions'),((0,0),(0,18))))
        return dict(state=np.pad(state14,(0,18)),actions=np.stack(actions),pair_valid=valid)


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--out',type=Path,required=True);p.add_argument('--base',type=Path,default=DEFAULT_BASE);p.add_argument('--motion',type=Path,default=DEFAULT_MOTION);p.add_argument('--no-motion',action='store_true');p.add_argument('--base-descriptor',type=Path,default=DEFAULT_BASE_DESCRIPTOR);p.add_argument('--motion-descriptor',type=Path);p.add_argument('--norm-stats',type=Path,default=DEFAULT_NORM);p.add_argument('--split',choices=('train','validation','test','all'),default='train');p.add_argument('--horizon',type=int,default=50);p.add_argument('--source-hash',choices=('full','selected'),default='full');a=p.parse_args()
    result=build(out=a.out,base=a.base,motion=None if a.no_motion else a.motion,norm_stats=a.norm_stats,split=a.split,horizon=a.horizon,base_descriptor=a.base_descriptor,motion_descriptor=a.motion_descriptor,full_source_hash=a.source_hash=='full')
    print(json.dumps(dict(status=result['status'],out=str(a.out),groups=result['groups'],pairs=result['pairs'],branches=result['branches']),indent=2))

if __name__=='__main__':main()
