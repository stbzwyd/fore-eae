from pathlib import Path
import json,numpy as np
E=Path('/data/yandong.wang/workspace/fore/v2/runs/20261020_eae');out={}
for model in ['fm42','obj14_control_4000','obj14_aux03_4000']:
 rows=[]
 for rep in (0,1):
  root=E/'eval/results'/f'craftdev_20261101_{model}_e0_r{rep}'
  for p in root.glob('handover_block/episode*/result.json'):
   r=json.loads(p.read_text());rr=r.get('rollouts',[])
   for row in rr:
    if row['condition']!='motion':continue
    inst=row.get('instruction_frames') or []
    pairs=[(a,b) for a,b in zip(row['frames'],inst) if a['verb']=='release' and b['verb']=='close']
    if not pairs:continue
    arm=('left','right').index(pairs[0][0]['arm']);k=row['step'];orig=next((a for a in rr if a['step']==k and a['condition']=='step'),None)
    if orig is None:continue
    with np.load(p.parent/f'step{k}_step.npz') as z:oc=z['closed'][:,arm].astype(bool)
    with np.load(p.parent/f'step{k}_motion.npz') as z:cc=z['closed'][:,arm].astype(bool)
    rows.append({'rep':rep,'task':r['task'],'episode':r['episode'],'step':k,'orig_start_closed':bool(orig['start'][pairs[0][0]['arm']+'_closed']),'orig_any_open':bool((~oc).any()),'orig_end_open':bool(not oc[-1]),'cf_all_closed':bool(cc.all()),'orig_success':bool(orig['success']),'orig_actions':orig['actions']})
 out[model]={'n':len(rows),'original_actually_opened':sum(x['orig_any_open'] for x in rows),'original_ended_open':sum(x['orig_end_open'] for x in rows),'changed_held_closed':sum(x['cf_all_closed'] for x in rows),'both_actual_open_and_hold':sum(x['orig_any_open'] and x['cf_all_closed'] for x in rows),'rows':rows}
print(json.dumps(out))
