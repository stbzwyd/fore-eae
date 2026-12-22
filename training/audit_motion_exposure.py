"""CPU-only exact data/exposure audit for the unchanged legacy CF sampler."""
import argparse
import collections
import datetime as dt
import hashlib
import json
from pathlib import Path
import time

ROOT=Path(__file__).resolve().parents[1]
BASE=ROOT/'training/cf_demos/dev8_ep0_29'
BASE_FRAMES=549787
FRACTION=.25
BATCH=64
UPDATES=5000


def load(p):return json.loads(Path(p).read_text())
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def now():return dt.datetime.now(dt.timezone.utc).isoformat()


def index_exposure(lo,hi,cf_frames,base_frames=BASE_FRAMES,fraction=FRACTION):
    total=int(round(base_frames/(1-fraction)));extra=total-base_frames;cycles,remainder=divmod(extra,cf_frames)
    count=cycles*(hi-lo)+max(0,min(hi,remainder)-lo)
    return dict(indices=count,probability=count/total,nominal_uniform_probability=(extra/total)*(hi-lo)/cf_frames,
                expected_per_batch=BATCH*count/total,expected_over_5000=UPDATES*BATCH*count/total)


def category(s):
    if s.get('pair_id') and s.get('variant')=='motion_alternative':return 'new_push'
    if s.get('pair_id') and s.get('variant')=='motion_true':return 'new_grasp'
    return 'original_'+s.get('kind','unknown')


def dataset_report(path):
    segments=load(path/'segments.json');frames=max(s['hi'] for s in segments);groups=collections.defaultdict(lambda:dict(frames=0,segments=0,indices=0,probability=0.,nominal_uniform_probability=0.,expected_per_batch=0.,expected_over_5000=0.));tasks=collections.defaultdict(lambda:dict(frames=0,indices=0,probability=0.))
    last=0
    for s in segments:
        assert s['lo']==last and s['hi']>last,'CF segments must be contiguous';last=s['hi']
        key=category(s);exposure=index_exposure(s['lo'],s['hi'],frames);g=groups[key];g['frames']+=s['hi']-s['lo'];g['segments']+=1
        for k in exposure:g[k]+=exposure[k]
        split=s.get('split','original_CF_training_ep0_29')
        t=tasks[(s.get('task','unknown'),split,key)];t['frames']+=s['hi']-s['lo'];t['indices']+=exposure['indices'];t['probability']+=exposure['probability']
    total=int(round(BASE_FRAMES/(1-FRACTION)));extra=total-BASE_FRAMES;cycles,remainder=divmod(extra,frames)
    assert sum(g['indices'] for g in groups.values())==extra
    return dict(path=str(path),cf_frames=frames,mixed_total_indices=total,base_indices=BASE_FRAMES,extra_indices=extra,actual_cf_fraction=extra/total,full_cycles=cycles,prefix_remainder=remainder,groups=dict(groups),per_task_split_kind=[dict(task=k[0],split=k[1],kind=k[2],**v) for k,v in sorted(tasks.items())],segments_sha256=sha(path/'segments.json'))


def audit(dataset,finisher=None):
    base=dataset_report(BASE);candidate=dataset_report(dataset);dilution={}
    for k,b in base['groups'].items():
        c=candidate['groups'].get(k,dict(probability=0.,expected_over_5000=0.))
        dilution[k]=dict(control_probability=b['probability'],augmented_probability=c['probability'],relative_change=c['probability']/b['probability']-1 if b['probability'] else None,delta_percentage_points=100*(c['probability']-b['probability']),control_expected_samples=b['expected_over_5000'],augmented_expected_samples=c['expected_over_5000'])
    result=dict(protocol='legacy_motion_exposure_v1',created_utc=now(),sampler='LEGACY_UNCHANGED_FROZEN',fraction_requested=FRACTION,batch_size=BATCH,updates=UPDATES,base=base,augmented=candidate,old_CF_redistribution=dilution,interpretation='Data augmentation changes both new-label exposure and the legacy CF prefix/remainder redistribution. Existing arm/object exposure is not exactly fixed.',rng_note='Same seed binds initialization/config, not every stochastic data path: CfDemoDataset uses np.random.default_rng() with fresh OS entropy.',training_started=False)
    if finisher:
        validation=load(finisher['validation']);plan=load(ROOT/'training/motion_pairs/candidates_20261026_push_v1/plan.json');by_id={c['pair_id']:c for c in plan['candidates']};counts=collections.defaultdict(lambda:dict(candidates=0,verified_pairs=0,true_frames=0,alternative_frames=0));
        for row in validation['results']:
            c=by_id[row['pair_id']]
            if c['motion_type']!='grasp_to_push':continue
            v=counts[(c['task'],c['split'])];v['candidates']+=1
            if row['positive']:
                v['verified_pairs']+=1;v['true_frames']+=row['evidence']['true']['frames'];v['alternative_frames']+=row['evidence']['alternative']['frames']
        result['all_collection_task_split_counts']=[dict(task=k[0],split=k[1],**v) for k,v in sorted(counts.items())]
        result['validation_source_sha256']=sha(finisher['validation'])
    return result


def main():
    p=argparse.ArgumentParser(description=__doc__);g=p.add_mutually_exclusive_group(required=True);g.add_argument('--dataset',type=Path);g.add_argument('--wait-for-finisher',type=Path);p.add_argument('--out',type=Path,required=True);a=p.parse_args();assert not a.out.exists()
    finisher=None
    if a.wait_for_finisher:
        while True:
            finisher=load(a.wait_for_finisher)
            if finisher['status']=='COMPLETE':break
            if finisher['status']=='FAILED_REVIEW_REQUIRED':raise RuntimeError('Finisher failed; no exposure/ready claim')
            waiting=a.out.with_name(a.out.name+'.waiting.json');waiting.write_text(json.dumps(dict(status='WAIT_FINISHER',heartbeat_utc=now(),finisher_phase=finisher['status']))+'\n');time.sleep(60)
        dataset=Path(finisher['combined_dataset'])
    else:dataset=a.dataset.resolve()
    result=audit(dataset,finisher)
    with a.out.open('x') as f:f.write(json.dumps(result,indent=2)+'\n')
    print(json.dumps(dict(out=str(a.out),status='COMPLETE',new_push_expected_per_batch=result['augmented']['groups'].get('new_push',{}).get('expected_per_batch',0.),training_started=False)))


if __name__=='__main__':main()
