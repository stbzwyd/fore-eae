from pathlib import Path
import json,sys,datetime,hashlib
import numpy as np
E=Path('/data/yandong.wang/workspace/fore/v2/runs/20261020_eae');P=E/'validation/craft_recovery_20261102/status_20261103_1104/behavior'
rows=[];summaries=[]
for rep in (0,1):
 detail=json.loads((P/f'rep{rep}.e0_v11.json').read_text());excluded={tuple(k) for k in detail['excluded_keys']}
 for model in ('fm42','obj14_full_4000'):
  root=E/'eval/results'/f'craftdev_20261101_{model}_e0_r{rep}'
  current=[]
  for path in sorted(root.glob('*/episode*/result.json')):
   res=json.loads(path.read_text());rollouts={(r['step'],r['condition']):r for r in res['rollouts']}
   for (step,cond),row in rollouts.items():
    if cond!='motion' or (res['task'],res['episode'],step,cond) in excluded:continue
    true,req=next(((f,g) for f,g in zip(row['frames'],row.get('instruction_frames') or row['frames']) if f!=g),(row['frames'][0],row['frames'][0]))
    if (true['verb'],req['verb'])!=('release','close'):continue
    arm=('left','right').index(true['arm'])
    for condition in ('step','motion'):
     r=rollouts[(step,condition)];trace=path.parent/f'step{step}_{condition}.npz'
     with np.load(trace) as z:closed=z['closed'][:,arm]
     item=dict(rep=rep,model=model,task=res['task'],episode=res['episode'],step=step,condition=condition,instruction=r['instruction'],arm=true['arm'],native_step_success=bool(r['success']),actions=r['actions'],trace_n=len(closed),all_closed=bool(np.all(closed)),ever_open=bool(np.any(~closed.astype(bool))),end_closed=bool(closed[-1]),source_json=str(path),source_npz=str(trace),source_json_sha256=hashlib.sha256(path.read_bytes()).hexdigest())
     rows.append(item);current.append(item)
  stats={}
  for condition in ('step','motion'):
   subset=[r for r in current if r['condition']==condition]
   stats[condition]={'n':len(subset),**{k:sum(r[k] for r in subset) for k in ['native_step_success','all_closed','ever_open','end_closed']}}
  summaries.append(dict(rep=rep,model=model,stats=stats))
report=dict(status='COMPLETE',utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),definition='Same informative release->close anchors; original step instruction vs close instruction. Gripper traces only; ever_open/end_closed are diagnostics, native step_success remains unchanged.',summaries=summaries,rows=rows)
with (P/'RELEASE_CLOSE_SELECTIVITY.json').open('x') as f:json.dump(report,f,indent=2)
print('RELEASECHECK:'+json.dumps(report))
