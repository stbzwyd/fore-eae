"""Incremental paired E0 v1.1 held-task reports from complete task/model triplets."""
from pathlib import Path
import collections,datetime,hashlib,json,sys,time,os
import numpy as np
H=Path(__file__).resolve().parent;E=H.parents[1];COHORT=os.environ.get('FORE_E0_COHORT','held8');W=E/'validation'/('unseen_e0_20261106' if COHORT=='held8' else 'added8_e0_20261106');sys.path[:0]=[str(E/'eval'),str(E/'validation/scaleup_20261104')]
import e0_v11 as e
import cf_expert_report
import six_panel_report_20261027_r2 as six
NAMES=['B0','P','bn42']
def read(p):return json.loads(p.read_text()) if p.exists() else {}
def put(p,d):
 p.parent.mkdir(exist_ok=True,parents=True);t=p.with_name(p.name+'.tmp');t.write_text(json.dumps(d,indent=2)+'\n');t.replace(p)
def calibration(tasks):
 distances=collections.defaultdict(list)
 for task in tasks:
  root=W/'results'/f'unseen1106_b0_calibration_{task}_r0'
  for p in root.glob('*/episode*/result.json'):
   result=read(p)
   for row in result.get('rollouts',[]):
    frames=row['frames']
    if row['condition']!='step' or not row['success'] or len(frames)!=1 or frames[0]['verb']!='grasp' or frames[0].get('obj') not in result['objects']:continue
    with np.load(p.parent/f"step{row['step']}_step.npz") as z:
     if not len(z['ee']):continue
     arm=('left','right').index(frames[0]['arm']);v=float(np.linalg.norm(z['ee'][:,arm]-z['objects'][:,result['objects'].index(frames[0]['obj'])],axis=-1).min())
    distances[task].append(dict(episode=result['episode'],step=row['step'],minimum_distance=v))
 r=dict(source='new_frozen_B0_task_local',definition='successful_single_frame_step_grasp_min_distance_p90',tasks={t:dict(n=len(rows),p90=float(np.percentile([x['minimum_distance'] for x in rows],90)),rows=rows) for t,rows in distances.items()});r['calibration_sha256']=hashlib.sha256(json.dumps(r,sort_keys=True).encode()).hexdigest();return r

def report_once():
 global NAMES
 optional=[n for n in ['expanded_plain','expanded_bn'] if any(read(p).get('complete') for p in (W/'results').glob('unseen1106_'+n+'_*_r0/summary.json'))]
 NAMES=['B0','P','bn42',*optional]
 plan=read(E/'validation/scaleup_20261104/EVAL_PLAN.json');tasks=plan['cf_unseen_tasks8'] if COHORT=='held8' else plan['cf_train_tasks16'][8:];progress={};ready={0:[],1:[]}
 for t in tasks:
  s=read(W/'scenes'/t/'runtime'/t/'progress.json');progress[t]=dict(accepted=len(s.get('accepted',[])),rejected=len(s.get('rejected',[])),technical_attempts=len(s.get('technical_failures',[])),target=20)
  for rep in [0,1]:
   labels=[f'unseen1106_{n}_{t}_r{rep}' for n in NAMES]+[f'unseen1106_b0_calibration_{t}_r0','feasibility_'+t]
   if all(read(W/'jobs'/n/'TERMINAL.json').get('status')=='COMPLETE' for n in labels):ready[rep].append(t)
 put(W/'PROGRESS.json',dict(utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),tasks=progress,ready_for_paired_report=ready,scene_selection='original expert only; no policy filtering'))
 for rep,ts in ready.items():
  if not ts:continue
  key=hashlib.sha256((','.join(ts)+'|'+','.join(NAMES)).encode()).hexdigest()[:12];out=W/'reports'/f'r{rep}_{key}'
  if (out/'SIX_PANEL.json').exists():continue
  th=calibration(ts);p90={t:v['p90'] for t,v in th['tasks'].items()};expert={}
  for t in ts:
   for p in (W/'feasibility'/t).glob('*/episode*/result.json'):
    r=read(p)
    for row in r.get('rows',[]):
     if row['kind'] in ['arm','object']:expert[r['task'],r['episode'],row['step'],row['caption']]=cf_expert_report.outcome(row)
  arms=[];diags=[]
  for name in NAMES:
   rows={};dg=[]
   for t in ts:
    a,d=e.load(str(W/'results'/f'unseen1106_{name}_{t}_r{rep}'),expert,p90);rows.update(a);dg.append(d)
   arms.append(rows);diags.append(dict(task_diagnostics=dg))
  full=e.build_report(NAMES,arms,diags,th,False)
  if full['paired_caption_or_frames_mismatches']:raise ValueError('Paired captions differ; preserved for diagnosis')
  kept=[k for k in sorted(set.intersection(*(set(a) for a in arms))) if not any(a[k]['trivial'] for a in arms)]
  panels={lab:six.named_stats(full['cells'].get(cell),NAMES) for lab,cell in six.FIELDS.items()}
  for lab,pred in [('all_motion',lambda k:k[3]=='motion'),('remaining_motion',lambda k:k[3]=='motion' and arms[0][k]['motion_pair']!='grasp->push')]:panels[lab]=six.named_stats(e.paired_stats([k for k in kept if pred(k)],arms,lambda r:r['motion_follow']),NAMES)
  contrasts={}
  for baseline,method in [('B0','P'),('P','bn42')]:
   ids=[NAMES.index(baseline),NAMES.index(method)];rr=e.build_report([baseline,method],[arms[i] for i in ids],[diags[i] for i in ids],th,False);contrasts[method+'_vs_'+baseline]=rr['cells']
  result=dict(status='COMPLETE' if len(ts)==8 else 'PARTIAL_COMPLETE_TASKS',tasks=ts,replicate=rep,names=NAMES,panels=panels,paired_contrasts=contrasts,scenes=len(ts)*20,excluded_trivial=full['excluded_trivial'],machines='A100 cluster; exact hosts retained in per-job receipts',cohort=COHORT,cf_unseen_not_base_unseen=COHORT=='held8',independent_noise_repeats_not_training_seeds=True,unsupported_conditions_excluded=True,missing_task_p90=sorted(set(ts)-set(p90)))
  put(out/'FULL_E0.json',full);put(out/'SIX_PANEL.json',result);put(W/f'LATEST_R{rep}.json',dict(report=str(out/'SIX_PANEL.json'),tasks=ts))
 return len(NAMES)==5 and all(len(ts)==8 for ts in ready.values())
if __name__=='__main__':
 for _ in range(7*24*12):
  try:
   if report_once():break
  except Exception as ex:put(W/'REPORT_ERROR.json',dict(utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),error=repr(ex)))
  time.sleep(300)
