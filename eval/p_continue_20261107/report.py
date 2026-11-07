"""Incremental CPU comparison of the approved4000->9000 budget control."""
from pathlib import Path
import datetime,hashlib,json,sys,time
E=Path(__file__).resolve().parents[2];H=Path(__file__).resolve().parent;W=E/'validation/p_continue_20261107'
sys.path[:0]=[str(E/'eval'),str(E/'validation/scaleup_20261104'),str(E/'eval/unseen_e0_20261106')]
import e0_v11 as e
import six_panel_report_20261027_r2 as six
import cf_expert_report
import importlib.util
_spec=importlib.util.spec_from_file_location('pnext_held_report',E/'eval/unseen_e0_20261106/report.py');held_report=importlib.util.module_from_spec(_spec);_spec.loader.exec_module(held_report)

def read(p):
 try:return json.loads(Path(p).read_text())
 except FileNotFoundError:return {}
def put(p,v):
 p.parent.mkdir(exist_ok=True,parents=True);t=p.with_suffix('.tmp');t.write_text(json.dumps(v,indent=2)+'\n');t.replace(p)
def e0_panels(roots,expert,th):
 p90={t:v['p90'] for t,v in th['tasks'].items()};names=list(roots);loaded=[e.load(str(p),expert,p90) for p in roots.values()];arms=[x[0] for x in loaded];r=e.build_report(names,arms,[x[1] for x in loaded],th,False)
 if r['paired_caption_or_frames_mismatches']:raise ValueError('Captions mismatch; results preserved')
 kept=[k for k in sorted(set.intersection(*(set(a) for a in arms))) if not any(a[k]['trivial'] for a in arms)]
 panels={lab:six.named_stats(r['cells'].get(cell),names) for lab,cell in six.FIELDS.items()}
 for label,pred in [('all_motion',lambda k:k[3]=='motion'),('remaining_motion',lambda k:k[3]=='motion' and arms[0][k]['motion_pair']!='grasp->push')]:panels[label]=six.named_stats(e.paired_stats([k for k in kept if pred(k)],arms,lambda x:x['motion_follow']),names)
 pairs={c.split('/')[1]:six.named_stats(v,names) for c,v in r['cells'].items() if c.startswith('motion/') and c.endswith('/judged_follow') and len(c.split('/'))==3}
 paired=e.build_report(['P9000','bn9000'],arms[-2:],[x[1] for x in loaded[-2:]],th,False)
 return dict(panels=panels,by_pair=pairs,contrast_bn9000_vs_P9000=paired['cells'],roots={k:str(v) for k,v in roots.items()},noise_repeat_not_training_seed=True)

def once():
 jobs=read(W/'MANIFEST.json')['jobs'];states={j['name']:read(W/'jobs'/j['name']/'TERMINAL.json') for j in jobs};out=W/'reports'
 def complete(name):return states.get(name,{}).get('status')=='COMPLETE'
 base=E/'validation/bn42_continue_20261106/eval_runtime/results'
 # Original dev E0: retain the existing4000 traces; no baseline reruns.
 for rep in [0,1]:
  label=f'pnext_20261107_9000_e0_r{rep}';target=out/f'CORE_E0_R{rep}.json'
  if complete(label) and not target.exists():
   roots={'P4000':E/'eval/results/a100pilot_20261105_p_e0_r0','bn4000':E/'validation/bn42_confirm_20261105/runtime/results/bn42confirm_20261105_e0_r0','P9000':W/'results/core'/label,'bn9000':base/f'bnext_20261106_9000_e0_r{rep}'}
   put(target,e0_panels(roots,e.expert_outcomes([e.EXPERT_RUN]),e.calibration()))
 # Frozen CF-unseen160: publish only complete matched task sets.
 held=E/'validation/unseen_e0_20261106';tasks=read(E/'validation/scaleup_20261104/EVAL_PLAN.json')['cf_unseen_tasks8']
 for rep in [0,1]:
  ready=[t for t in tasks if all(complete(f'pnext1107_{m}_{t}_r{rep}') for m in ['P9000','bn9000'])]
  if not ready:continue
  key=hashlib.sha256(','.join(ready).encode()).hexdigest()[:12];target=out/f'HELD8_R{rep}_{key}.json'
  if target.exists():continue
  th=held_report.calibration(ready);expert={}
  for t in ready:
   for p in (held/'feasibility'/t).glob('*/episode*/result.json'):
    r=read(p)
    for row in r.get('rows',[]):
     if row['kind'] in ['arm','object']:expert[r['task'],r['episode'],row['step'],row['caption']]=cf_expert_report.outcome(row)
  # Reduce task subsets via read-only load aggregation; source roots are task-local.
  names=['P4000','bn4000','P9000','bn9000'];loaded={n:({},[]) for n in names};p90={t:v['p90'] for t,v in th['tasks'].items()}
  for n in names:
   for t in ready:
    root=(held/'results'/f'unseen1106_{"P" if n=="P4000" else "bn42"}_{t}_r{rep}') if n in ['P4000','bn4000'] else W/'results/held8'/f'pnext1107_{n}_{t}_r{rep}'
    a,d=e.load(str(root),expert,p90);loaded[n][0].update(a);loaded[n][1].append(d)
  arms=[loaded[n][0] for n in names];diags=[dict(task_diagnostics=loaded[n][1]) for n in names];r=e.build_report(names,arms,diags,th,False)
  if r['paired_caption_or_frames_mismatches']:raise ValueError('Held-task captions differ')
  kept=[k for k in sorted(set.intersection(*(set(a) for a in arms))) if not any(a[k]['trivial'] for a in arms)]
  panels={lab:six.named_stats(r['cells'].get(cell),names) for lab,cell in six.FIELDS.items()}
  for label,pred in [('all_motion',lambda k:k[3]=='motion'),('remaining_motion',lambda k:k[3]=='motion' and arms[0][k]['motion_pair']!='grasp->push')]:panels[label]=six.named_stats(e.paired_stats([k for k in kept if pred(k)],arms,lambda x:x['motion_follow']),names)
  put(target,dict(status='COMPLETE' if len(ready)==8 else 'PARTIAL_MATCHED_TASKS',tasks=ready,replicate=rep,panels=panels,contrast_bn9000_vs_P9000=e.build_report(['P9000','bn9000'],arms[-2:],diags[-2:],th,False)['cells'],scene_count=20*len(ready),same_training_seed42=True))
 # Paired standard E1 from actual shared scene keys, retaining all budgets.
 label='pnext_20261107_9000_e1_r0';target=out/'CORE_E1_PAIRED.json'
 if complete(label) and not target.exists():
  roots={'P4000':E/'eval/results/a100pilot_20261105_p_e1_r0','bn4000':E/'validation/bn42_confirm_20261105/runtime/results/bn42confirm_20261105_e1_r0','P9000':W/'results/core'/label,'bn9000':base/'bnext_20261106_9000_e1_r0'}
  loaded=[]
  for root in roots.values():
   rows={}
   for p in root.glob('*/episode*/result.json'):
    r=read(p);rows[r['task'],r['episode']]=r
   loaded.append(rows)
  if any(set(v)!=set(loaded[0]) for v in loaded) or len(loaded[0])!=160:raise ValueError('E1 matched160 scene coverage differs')
  put(target,dict(names=list(roots),statistics=six.named_stats(e.paired_stats(sorted(loaded[0]),loaded,lambda r:bool(r['success'])),list(roots)),roots={k:str(v) for k,v in roots.items()},comparison='P9000 vs bn9000 matched budgets;4000 rows retained as learning curve'))
 # E1/hard raw summaries and variant's three columns are always retained.
 summary={j['name']:states[j['name']].get('summary') for j in jobs if complete(j['name'])}
 variant={}
 for j in jobs:
  if j['kind']!='variant' or not complete(j['name']):continue
  root=Path(j['summary']).parent;counts={}
  for p in root.rglob('result.json'):
   r=read(p);v=r.get('verdict',{})
   if not r.get('complete') or 'variant' not in r:continue
   z=counts.setdefault(r['variant'],dict(n=0,task_completed=0,requested_arm=0,both=0,unknown=0));z['n']+=1;z['task_completed']+=v.get('original_goal_success') is True;z['requested_arm']+=v.get('requested_arm_key_actions') is True;z['both']+=v.get('constrained_success') is True;z['unknown']+=v.get('constrained_success') is None
  variant[j['name']]=counts
 put(out/'PROGRESS.json',dict(utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),completed=len(summary),expected=len(jobs),summaries=summary,variant_three_columns=variant,original_and_swapped_separate=True))
 return len(summary)==len(jobs)
if __name__=='__main__':
 for _ in range(14*24*12):
  try:
   if once():break
  except Exception as x:put(W/'REPORT_ERROR.json',dict(utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),error=repr(x)))
  time.sleep(300)
