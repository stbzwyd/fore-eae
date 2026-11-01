"""Expected existing ordinary-FM coverage, not a new sampler or training log."""
import argparse
import datetime as dt
import hashlib
import json
from pathlib import Path
import numpy as np

def read(p):return json.loads(Path(p).read_text())
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def slot_counts(indices,cf_size,extra_slots):
    cycles,remainder=divmod(extra_slots,cf_size)
    return cycles+(np.asarray(indices)<remainder).astype(np.int64)
def compute(audit_path,exposure_path):
    audit=read(audit_path);exposure=read(exposure_path);aug=exposure['augmented'];segments_path=Path(aug['path'])/'segments.json';segments=read(segments_path)
    lookup={(s['pair_id'],s['variant']):s for s in segments if s.get('pair_id')};total=aug['mixed_total_indices'];budget=exposure['updates']*exposure['batch_size'];rows=[]
    for pair in audit['rows']:
        for name,variant in [('true','motion_true'),('alternative','motion_alternative')]:
            s=lookup[pair['pair_id'],variant];n=s['hi']-s['lo'];local=np.arange(n);slots=slot_counts(s['lo']+local,aug['cf_frames'],aug['extra_indices']);row=dict(pair_id=pair['pair_id'],task=pair['task'],branch=name,frames=n,cf_global_lo=s['lo'],mixture_slot_counts=list(map(int,np.unique(slots))),slots=int(slots.sum()),expected_draws=float(slots.sum()/total*budget),events={})
            for event,d in [('first14d',pair['forks']['raw_max14']['1e-06']['state_row']),('gripper_gap_gt_005',pair['events']['gripper_command_gap_gt_005_state_row']),('closed_flag_difference',pair['events']['closed_flag_difference_state_row'])]:
                contains=(local<d)&(local+audit['horizon']>=d) if d is not None else np.zeros(n,bool)
                after=local>=d if d is not None else np.zeros(n,bool)
                real_target_steps=local[:,None]+1+np.arange(audit['horizon'])[None,:]
                real_target_after=(real_target_steps<n)&(real_target_steps>=d) if d is not None else np.zeros_like(real_target_steps,bool)
                row['events'][event]=dict(fork_state_row=d,anchors_with_H_containing_event=int(contains.sum()),slots_with_H_containing_event=int(slots[contains].sum()),expected_draws_H_containing_event=float(slots[contains].sum()/total*budget),after_event_observation_frames=int(after.sum()),after_event_slots=int(slots[after].sum()),expected_after_event_draws=float(slots[after].sum()/total*budget),real_post_event_target_slots=int(np.sum(real_target_after*slots[:,None])))
            row['total_real_target_slots']=int(np.sum((real_target_steps<n)*slots[:,None]));row['endpoint_held_target_slots']=int(np.sum((real_target_steps>=n)*slots[:,None]));rows.append(row)
    groups={}
    for name in ['true','alternative','all']:
        chosen=[r for r in rows if name=='all' or r['branch']==name];slots=sum(r['slots'] for r in chosen)
        groups[name]=dict(branches=len(chosen),frames=sum(r['frames'] for r in chosen),mixture_slots=slots,probability_all_main_samples=slots/total,expected_draws=slots/total*budget,real_target_slots=sum(r['total_real_target_slots'] for r in chosen),endpoint_held_target_slots=sum(r['endpoint_held_target_slots'] for r in chosen),events={event:{key:sum(r['events'][event][key] for r in chosen) for key in ['anchors_with_H_containing_event','slots_with_H_containing_event','expected_draws_H_containing_event','after_event_observation_frames','after_event_slots','expected_after_event_draws','real_post_event_target_slots']} for event in rows[0]['events']})
    return dict(protocol='existing_motion_main_fm_fork_exposure_v1',created_utc=dt.datetime.now(dt.timezone.utc).isoformat(),implementation_sha256=sha(__file__),inputs={str(p):sha(p) for p in [audit_path,exposure_path,segments_path]},model_or_sampler_modified=False,exposure_kind='Expected shuffled-index exposure under the already frozen legacy mixture; not observed optimized batches and not independent physical actions.',frozen_recipe=dict(batch_size=exposure['batch_size'],updates=exposure['updates'],main_draws_budget=budget,mixed_total_indices=total,cf_frames=aug['cf_frames'],extra_slots=aug['extra_indices'],cycles=aug['full_cycles'],prefix_remainder=aug['prefix_remainder']),groups=groups,rows=rows)
def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--audit',type=Path,required=True);p.add_argument('--exposure',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args();r=compute(a.audit,a.exposure)
    with a.out.open('x') as f:json.dump(r,f,indent=2);f.write('\n')
    print(json.dumps(r['groups'],indent=2))
if __name__=='__main__':main()
