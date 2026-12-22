"""Paired same-H20 motion-data E1 constraints, independently for seeds42/43."""
import argparse
import datetime as dt
import hashlib
import json
from pathlib import Path
import sys
import recovery_e1_paired_20261026 as core
ROOT=Path(__file__).resolve().parents[1]
ROLES=('reference_r0','reference_r1','candidate_r0','candidate_r1')
CORE_SHA='d65281550e6fdc573e05727bbc1dc609e9e117b7b746790341ff8062f2aaba64'


def bindings(seed):
    if seed not in (42,43):raise core.Review('Only registered seed42/43')
    return {role:dict(run=('e1r1_' if role.endswith('1') else 'e1_')+'motion_v2'+('control' if role.startswith('reference') else 'push')+'s'+str(seed)+'_exec25_dev8',
        experiment='motion_data_v2_'+('control' if role.startswith('reference') else 'push')+'_s'+str(seed),replicate=int(role[-1])) for role in ROLES}


def validate_spec(spec,expected):
    checkpoint=Path(spec.get('checkpoint',''))
    if (spec.get('name')!=expected['run'] or spec.get('arm')!='fixed' or spec.get('execute')!=25 or spec.get('variant')!='check' or
        spec.get('replicate',0)!=expected['replicate'] or spec.get('episodes')!=list(range(20)) or
        len(spec.get('tasks',[]))!=8 or set(spec.get('tasks',[]))!=set(core.TASKS) or
        checkpoint.name!='5000' or checkpoint.parent.name!=expected['experiment'] or
        any(k in spec for k in ('scene_panel','worker','conditions','budget_min','candidates','select','max_steps'))):raise core.Review('Fixed same-H20 E1 spec/checkpoint/replicate differs')


def load(root,seed):
    arms={};paths=[]
    for role,expected in bindings(seed).items():
        base=root/expected['run'];spec=core.read(base/'spec.json');summary=core.read(base/'summary.json')
        paths.extend([base/'spec.json',base/'summary.json']);validate_spec(spec,expected)
        if summary.get('name')!=expected['run']:raise core.Review('E1 summary identity differs')
        if summary.get('complete') is not True or summary.get('episodes')!=160 or summary.get('expected')!=160:raise core.Waiting('Incomplete160scene E1 summary')
        rows={}
        for path in sorted(base.glob('*/episode*/result.json')):
            value=core.read(path);paths.append(path);scene=(value.get('task'),value.get('episode'))
            if scene not in core.SCENES or scene in rows or value.get('replicate',expected['replicate'])!=expected['replicate']:raise core.Review('Unexpected/duplicate E1 scene orreplicate')
            if path.parent.name!=f'episode{scene[1]:03d}' or path.parent.parent.name!=scene[0]:raise core.Review('E1 scene path differs')
            success=value.get('success')
            if type(success) not in (bool,int) or success not in (0,1):raise core.Waiting('Incomplete E1 success label')
            rows[scene]=int(success)
        if set(rows)!=core.SCENES:raise core.Waiting('E1 scenes incomplete; no intersection')
        arms[role]=rows
    return arms,paths


def assess(root):
    if core.sha(core.__file__)!=CORE_SHA:raise core.Review('Frozen E1 statistics engine changed')
    report=dict(protocol='motion_data_E1_paired320_v1',created_utc=dt.datetime.now(dt.timezone.utc).isoformat(),source_sha256=core.sha(__file__),statistics_source_sha256=CORE_SHA,per_seed={})
    for seed in (42,43):
        try:
            arms,paths=load(root,seed);before={str(p):core.sha(p) for p in paths}
            stats=core.statistics(arms)
            if before!={str(p):core.sha(p) for p in paths}:raise core.Review('E1 input changed during analysis')
            report['per_seed'][str(seed)]=dict(status='COMPLETE',bindings=bindings(seed),statistics=stats,raw_sha256=before)
        except core.Waiting as error:report['per_seed'][str(seed)]=dict(status='WAITING_DATA',error=str(error))
    complete=all(x['status']=='COMPLETE' for x in report['per_seed'].values())
    report['status']='COMPLETE_PAIRED_E1' if complete else 'WAITING_DATA'
    if complete:report['both_seeds_support_5pp_noninferiority']=all(x['statistics']['excludes_decline_below_minus_5pp'] for x in report['per_seed'].values())
    report['scope']='Report each fixed-seed contrast with same-scene paired noise reps. A nonsignificant difference is not noninferiority. No training-seed population inference.'
    return report


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--results-root',type=Path,default=ROOT/'eval/results');p.add_argument('--output',type=Path);a=p.parse_args()
    try:r=assess(a.results_root)
    except core.Review as error:r=dict(status='WAIT_PROTOCOL_REVIEW',error=str(error))
    if a.output:
        a.output.parent.mkdir(parents=True,exist_ok=True)
        with a.output.open('x') as f:json.dump(r,f,indent=2);f.write('\n')
    print(json.dumps(r,indent=2))
if __name__=='__main__':main()
