"""NEW validation/test-only first-observation motion pack for CPU diagnostics.

Never changes build_motion_demos.py or any train dataset. Full raw receipt,
artifact, source scene identity and actual(task,seed) split checks precede use.
Output retains SameStartPairsDataset API; manifest split prevents train launcher
acceptance. No shifted sibling actions or later-state equivalence is assumed.
"""
import argparse
import collections
import copy
import datetime as dt
import json
from pathlib import Path
import sys
import numpy as np
from build_same_start_pairs import SameStartPairsDataset,array_sha,make_chunk,sha,PROTOCOL

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'training'))
import prepare_motion_pairs as contract

def assert_scene_split(assignments,task,seed,split):
    key=(task,seed)
    contract.require(seed>=200000,'Official scene cannot enter private diagnostics')
    contract.require(key not in assignments or assignments[key]==split,'Actual(task,seed) crosses splits')
    assignments[key]=split

def select(plan,validation,split):
    contract.require(split in ('validation','test'),'This builder never packs train data')
    by_id={c['pair_id']:c for c in plan['candidates']};seen=set();out=[]
    for row in validation['results']:
        contract.require(row['pair_id'] in by_id and row['pair_id'] not in seen,'Unknown/duplicate validation result');seen.add(row['pair_id'])
        candidate=by_id[row['pair_id']]
        contract.require(row['split']==candidate['split']==contract.split_for(candidate['episode']),'Candidate/result split differs')
        if row.get('positive') is True and row.get('status')=='positive_verified' and row['split']==split:out.append((candidate,row))
    contract.require(out,'No verified diagnostic motion pairs')
    return out

def build(*,legacy_pack,train_pack,plan_path,validation_path,out,split='validation'):
    out=Path(out).resolve();contract.require(not out.exists(),'Preserve existing outputs; use a new diagnostic pack')
    legacy=SameStartPairsDataset(legacy_pack);train=SameStartPairsDataset(train_pack)
    contract.require(legacy.manifest['split']==split and all(p['split']==split for p in legacy.meta['pairs']),'Legacy input is not the requested diagnostic split')
    contract.require(train.manifest['split']=='train','Explicit train-pack exclusion reference required')
    plan_path=Path(plan_path).resolve();validation_path=Path(validation_path).resolve();plan=contract.load(plan_path);validation=contract.load(validation_path);plan_sha=sha(plan_path)
    contract.require(validation['protocol']=='motion_pair_validation_v1' and validation['plan_sha256']==plan_sha,'Validation/plan identity differs')
    chosen=select(plan,validation,split)
    # verify_plan validates the unchanged schema and every selected immutable
    # result/panel/expert SHA, actual accepted seed, true/alternative semantics.
    selected_plan=copy.deepcopy(plan);selected_plan['candidates']=[c for c,_ in chosen];contract.verify_plan(selected_plan)
    assignments={}
    for c in plan['candidates']:assert_scene_split(assignments,c['task'],c['seed'],c['split'])
    for g in train.meta['groups']+legacy.meta['groups']:assert_scene_split(assignments,g['task'],g['actual_seed'],g['split'])
    train_scenes={(g['task'],g['actual_seed']) for g in train.meta['groups']}
    contract.require(all((c['task'],c['seed']) not in train_scenes for c,_ in chosen),'Diagnostic motion scene occurs in train pack')
    meta=copy.deepcopy(legacy.meta);images=[np.array(x,copy=True) for x in legacy.images];states=[np.array(x,copy=True) for x in legacy.states];actions=[np.array(x,copy=True) for x in legacy.actions];valid=[np.array(x,copy=True) for x in legacy.valid]
    image_ids={(array_sha(states[i]),array_sha(images[g['image_id']])):g['image_id'] for i,g in enumerate(meta['groups'])}
    raw_proof={};source_proof={};horizon=legacy.manifest['horizon'];full_starts={}
    for c,row in chosen:
        receipt_path=Path(row['receipt_path']).resolve();receipt_sha=sha(receipt_path);contract.require(receipt_sha==row['receipt_sha256'],'Validated receipt SHA changed');receipt=contract.load(receipt_path)
        evidence=contract.validate_execution(c,receipt,receipt_path,plan_sha,plan['thresholds'])
        first_state=first_image=None;bid=[];gid=len(meta['groups'])
        for label,kind in [('true','true'),('alternative','motion')]:
            e=evidence[label];artifact=Path(e['artifact_path']);contract.require(sha(artifact)==e['artifact_sha256'],'Raw artifact changed after validation')
            with np.load(artifact,allow_pickle=False) as z:
                q=np.array(z['qpos'],copy=True);image=np.stack([z[name][0] for name in ('head','left','right')])
            contract.require(q.dtype==np.float32 and q.ndim==2 and q.shape[1]==14 and image.shape==(3,240,320,3) and image.dtype==np.uint8,'Diagnostic raw action/image contract differs')
            if first_state is None:first_state=q[0].copy();first_image=image
            else:contract.require(np.array_equal(q[0],first_state) and np.array_equal(image,first_image),'Motion group first qpos14/threeRGB differ')
            chunk,mask=make_chunk(q,dict(lo=0,hi=len(q)),horizon);bidx=len(meta['branches']);bid.append(bidx);actions.append(chunk);valid.append(mask)
            meta['branches'].append(dict(source_dataset='raw_verified_motion_'+split,source_segment_index=None,source_group='motion/'+c['pair_id'],source_lo=0,source_hi=len(q),caption=c[label]['caption'],kind=kind,variant='motion_'+label,valid_actions=int(mask.sum()),raw_receipt=str(receipt_path),raw_artifact=str(artifact),raw_artifact_sha256=e['artifact_sha256'],physical_scope='full_initial_physical_state_match_at_recorded_tolerances',action_raw_sha256=array_sha(chunk),source_start_qpos_sha256=array_sha(q[0]),source_start_rgb_sha256=array_sha(image)))
            raw_proof[str(artifact)]=dict(bytes=artifact.stat().st_size,sha256=e['artifact_sha256'],full_sha_verified_this_build=True)
        key=(array_sha(first_state),array_sha(first_image))
        if key not in image_ids:image_ids[key]=len(images);images.append(first_image)
        states.append(first_state);meta['groups'].append(dict(group_id='motion:motion/'+c['pair_id'],task=c['task'],episode=c['episode'],actual_seed=c['seed'],step=c['step'],split=split,image_id=image_ids[key],branches=bid,physical_scope='full_initial_physical_state_match_at_recorded_tolerances'))
        meta['pairs'].append(dict(group_index=gid,branch_a=bid[0],branch_b=bid[1],kind='motion|true',split=split))
        source_proof[str(receipt_path)]=dict(bytes=receipt_path.stat().st_size,sha256=receipt_sha,full_sha_verified_this_build=True)
        full_starts[c['pair_id']]=dict(receipt=str(receipt_path),receipt_sha256=receipt_sha,start_comparison=receipt['start_comparison'],validated_against_full_recorded_start_tree=True)
        for prefix in ('result','panel','expert'):
            p=Path(c['source'][prefix+'_path']);source_proof[str(p)]=dict(bytes=p.stat().st_size,sha256=c['source'][prefix+'_sha256'],full_sha_verified_this_build=True)
        print(json.dumps(dict(completed_motion=len(full_starts),expected_motion=len(chosen),pair_id=c['pair_id'])),flush=True)
    out.mkdir(parents=True);np.save(out/'images.npy',np.stack(images));np.save(out/'state.npy',np.stack(states));np.save(out/'actions_absolute14.npy',np.stack(actions));np.save(out/'action_valid.npy',np.stack(valid));(out/'metadata.json').write_text(json.dumps(meta,indent=2)+'\n');(out/'norm_stats.json').write_bytes((legacy.path/'norm_stats.json').read_bytes())
    outputs={name:dict(bytes=(out/name).stat().st_size,sha256=sha(out/name)) for name in ('images.npy','state.npy','actions_absolute14.npy','action_valid.npy','metadata.json','norm_stats.json')}
    manifest=dict(protocol=PROTOCOL,status='PASS',created_utc=dt.datetime.now(dt.timezone.utc).isoformat(),builder_sha256=sha(__file__),horizon=horizon,split=split,diagnostic_only=True,for_training=False,groups=len(meta['groups']),branches=len(meta['branches']),pairs=len(meta['pairs']),deduplicated_image_observations=len(images),pair_kinds=dict(collections.Counter(p['kind'] for p in meta['pairs'])),pair_tasks=dict(collections.Counter(meta['groups'][p['group_index']]['task'] for p in meta['pairs'])),outputs=outputs,
        legacy_pack=dict(path=str(legacy.path),manifest_sha256=sha(legacy.path/'manifest.json'),verified_all_output_files=True,pairs=len(legacy)),excluded_train_pack=dict(path=str(train.path),manifest_sha256=sha(train.path/'manifest.json'),verified_all_output_files=True),motion_plan=dict(path=str(plan_path),sha256=plan_sha),motion_validation=dict(path=str(validation_path),sha256=sha(validation_path)),motion_pairs_added=len(chosen),full_initial_state_receipts=full_starts,source_raw_artifacts=raw_proof,source_raw_receipts=source_proof,
        actual_scene_split=[dict(task=t,seed=s,split=v) for (t,s),v in sorted(assignments.items())],pairing_scope='Only independently verified exact same first qpos14 and threeRGB, successful branch qpos[1:H+1]; recorded full initial physical-state comparison at original tolerances.',short_segment_rule='Endpoint-held inputs; action_valid false beyond each actually recorded next state.',normalization=legacy.manifest['normalization'],old_train_pack_modified=False,old_motion_training_dataset_modified=False,whole_model_scene_holdout_claimed=False,holdout_caveat='Held out of this exact auxiliary training pack by actual(task,seed); no unverified claim about every historical model/data exposure.')
    (out/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
    check=SameStartPairsDataset(out);contract.require(len(check)==len(legacy)+len(chosen),'Output API pair count differs')
    return manifest

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--legacy-pack',type=Path,required=True);p.add_argument('--train-pack',type=Path,required=True);p.add_argument('--plan',type=Path,required=True);p.add_argument('--validation',type=Path,required=True);p.add_argument('--split',choices=('validation','test'),default='validation');p.add_argument('--out',type=Path,required=True);a=p.parse_args();r=build(legacy_pack=a.legacy_pack,train_pack=a.train_pack,plan_path=a.plan,validation_path=a.validation,out=a.out,split=a.split);print(json.dumps(dict(out=str(a.out),groups=r['groups'],pairs=r['pairs'],motion_added=r['motion_pairs_added'],pair_kinds=r['pair_kinds']),indent=2))
if __name__=='__main__':main()
