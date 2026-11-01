"""CPU-only prospective common-input bridge coverage; never adjusts its gates."""
import argparse
import datetime as dt
import json
from pathlib import Path
import numpy as np
from build_same_start_pairs import SameStartPairsDataset,sha


def quantiles(values):
    return dict(zip(('min','q05','q25','median','q75','q95','max'),map(float,np.quantile(values,[0,.05,.25,.5,.75,.95,1]))))


def assess(pack):
    dataset=SameStartPairsDataset(pack);rows=[]
    for i in range(len(dataset)):
        normalized=dataset.normalized_pair_for_audit(i);meta=dataset.get_meta(i)
        delta=normalized['actions'][0,:,:14]-normalized['actions'][1,:,:14]
        valid=normalized['pair_valid']
        r2=float(np.square(delta[valid]).sum(dtype=np.float64));r=float(np.sqrt(r2))
        threshold=max(.5,r/(r+2))
        scaled=np.clip((threshold-.001)/.999,0,1)
        probability=float(-np.expm1(1.5*np.log(scaled))) if scaled>0 else 1.
        rows.append(dict(pair_index=i,group_id=meta['group']['group_id'],task=meta['group']['task'],kind=meta['pair']['kind'],valid_horizon=int(valid.sum()),r2_sum=r2,r=r,t_threshold=threshold,p_eligible=probability))
    def summary(selected):
        return dict(pairs=len(selected),r2_sum_quantiles=quantiles([r['r2_sum'] for r in selected]),t_threshold_quantiles=quantiles([r['t_threshold'] for r in selected]),eligible_probability_quantiles=quantiles([r['p_eligible'] for r in selected]),mean_eligible_probability=float(np.mean([r['p_eligible'] for r in selected])),fraction_probability_below_01=float(np.mean([r['p_eligible']<.01 for r in selected])))
    by_kind={k:summary([r for r in rows if r['kind']==k]) for k in sorted({r['kind'] for r in rows})}
    # Separately report single-change groups and the mixed arm/object pairs.
    by_family={name:summary([r for r in rows if r['kind'] in kinds]) for name,kinds in [('arm',{'arm|true'}),('object',{'object|true','object|object'}),('motion',{'motion|true'}),('mixed_arm_object',{'arm|object'})] if any(r['kind'] in kinds for r in rows)}
    return dict(protocol='common_input_overlap_coverage_cpu_v1',created_utc=dt.datetime.now(dt.timezone.utc).isoformat(),pack=str(Path(pack).resolve()),pack_manifest_sha256=sha(Path(pack)/'manifest.json'),implementation_sha256=sha(__file__),frozen_gate=dict(min_t=.5,mahalanobis_sum_max=4.0,formula='r2=sum_{valid H,real14D}(aA-aB)^2; threshold=max(.5,sqrt(r2)/(sqrt(r2)+2))',time_distribution='t=.001+.999*Beta(1.5,1)',eligibility_probability='1-((threshold-.001)/.999)^1.5',normalization='B0 action quantiles, joint-relative commonq, gripper6/13 absolute, exactly one1e-6 denominator'),weighting='uniform unordered pair as this sidecar enumerates; not group-uniform',scope='Prospective input coverage only. No trained model or behavior effect claimed; no threshold or sampling schedule adjusted.',overall=summary(rows),by_kind=by_kind,by_family=by_family,rows=rows)


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--pack',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args();result=assess(a.pack)
    with a.out.open('x') as f:json.dump(result,f,indent=2);f.write('\n')
    print(json.dumps(dict(out=str(a.out),overall=result['overall'],by_family=result['by_family']),indent=2))
if __name__=='__main__':main()
