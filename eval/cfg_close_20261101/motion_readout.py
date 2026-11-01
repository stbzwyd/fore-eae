"""Offline CFG motion classification; immutable output, no training/evaluation."""
import collections
import hashlib
import json
import os
from pathlib import Path
import sys
os.environ['CUDA_VISIBLE_DEVICES']=''
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'eval'))
sys.path.insert(0,str(ROOT/'eval/cfg_scan_20261031'))
import s3_motion_follow as motion
import report_select as report

def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()

def main():
    out=ROOT/'validation/cfg_stop_20261101/MOTION_CLASSIFICATION.json'
    if out.exists():raise ValueError('Keep old output; use a new version for corrections')
    directory=ROOT/'eval/cfg_scan_20261031'
    registry=json.loads((directory/'REGISTRY.json').read_text())
    state=json.loads((directory/'runtime/state.json').read_text())
    groups={}
    for seed in (42,43):
        jobs=sorted([j for j in registry['jobs'] if j['kind']=='e0' and j['model_group']==f'fm{seed}'],key=lambda j:j['guidance_scale'])
        assert len(jobs)==4
        actual=[report.actual_job(j,state) for j in jobs]
        assert all(actual),'Incomplete comparison'
        report.check_pair_protocol(actual)
        names=[j['name'] for j in actual]
        arms=[motion.load(n) for n in names]
        assert all(set(a)==set(arms[0]) for a in arms),'Raw motion coverage differs'
        keys=[k for k in sorted(arms[0]) if all(a[k]['informative'] and a[k]['follow'] is not None for a in arms)]
        assert all(len({a[k]['pair'] for a in arms})==1 for k in keys)
        per_pair={};raw=[]
        for pair in sorted({arms[0][k]['pair'] for k in keys})+['remaining_motion','all_judged_motion']:
            ks=[k for k in keys if pair=='all_judged_motion' or (pair=='remaining_motion' and arms[0][k]['pair']!='grasp->push') or arms[0][k]['pair']==pair]
            values=[]
            for job,a in zip(actual,arms):
                follow=sum(bool(a[k]['follow']) for k in ks)
                original_only=sum(bool(a[k]['ignored']) and not a[k]['follow'] for k in ks)
                neither=sum(not a[k]['follow'] and not a[k]['ignored'] for k in ks)
                both=sum(bool(a[k]['follow']) and bool(a[k]['ignored']) for k in ks)
                assert follow+original_only+neither==len(ks)
                values.append(dict(name=job['name'],scale=job['guidance_scale'],n=len(ks),
                    follow=follow,original_only=original_only,neither=neither,both_in_follow=both,
                    original_proxy_total=original_only+both))
            per_pair[pair]=values
        for k in keys:
            raw.append(dict(key=k,pair=arms[0][k]['pair'],outcomes=[dict(follow=bool(a[k]['follow']),original_proxy=bool(a[k]['ignored'])) for a in arms]))
        metadata={}
        for j in actual:
            root=Path(j['out'])
            for p in [root/'summary.json',root/'spec.json',root/'BATCH_LAUNCH.json',directory/'reports/sources'/(j['name']+'.json')]:
                if p.exists():metadata[str(p)]=sha(p)
        stage1=directory/'reports/stage1'/f'fm{seed}.json'
        summary=json.loads(stage1.read_text()) if stage1.exists() else {}
        groups[str(seed)]=dict(jobs=actual,n=len(keys),excluded_or_unjudged=len(arms[0])-len(keys),
            pairs=per_pair,rows=raw,source_sha=metadata,whole160=summary.get('whole160'),
            stage1_source=str(stage1),stage1_sha=sha(stage1) if stage1.exists() else None)
    result=dict(status='COMPLETE',machine='h20-4',batch='h20_cfgscan_20261031_v1',groups=groups,
        definition='Three disjoint categories: judged follow (including overlap), original-end-state proxy only, neither. Overlap is also reported explicitly.',
        caveats=['Neither is a failure category, not a validated measure of random motion.',
                 'Original end-state success is a proxy, not a semantic proof of ignoring language.',
                 'Existing motion judge and its known threshold limitations are unchanged.',
                 'Counts use paired informative, judgeable rows; unsupported motion pairs are excluded, not counted as failures.'],
        code_sha={str(p):sha(p) for p in [Path(__file__),ROOT/'eval/s3_motion_follow.py',directory/'report_select.py']})
    out.parent.mkdir(exist_ok=True,parents=True)
    with out.open('x') as f:json.dump(result,f,indent=2);f.write('\n')
    print(json.dumps({s:{k:v for k,v in g['pairs'].items() if k in ('grasp->push','remaining_motion')} for s,g in groups.items()}))

if __name__=='__main__':main()
