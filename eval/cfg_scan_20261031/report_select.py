"""CPU-only finite reporting, prespecified CFG selection, and phase2 admission."""
import argparse,copy,datetime,fcntl,hashlib,json,os,subprocess,sys,time,traceback,uuid
from pathlib import Path
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[1];EVAL=ROOT/'eval';WORK=HERE/'runtime';OUT=HERE/'reports';sys.path.insert(0,str(EVAL));sys.path.insert(0,str(HERE))
os.environ['CUDA_VISIBLE_DEVICES']='';os.environ['JAX_PLATFORMS']='cpu';os.environ['OPENBLAS_NUM_THREADS']='1'
import ledger_support as ledger
ledger.ROOT=ROOT;ledger.LEDGER=HERE/'RESULTS_LEDGER.md';ledger.STORE=HERE/'ledger';ledger.EVENTS=ledger.STORE/'events.jsonl'
from controller_r2 import read,atomic,now,jobs_and_phase2

def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def once(p,value):
 p=Path(p);p.parent.mkdir(parents=True,exist_ok=True)
 if p.exists():return read(p)
 with p.open('x') as f:json.dump(value,f,indent=2,allow_nan=False);f.write('\n')
 return value

def write_entry(key,entry):
 path=HERE/'ledger_entries'/(key+'.json');once(path,entry);ledger.append([read(path)])

def actual_job(job,state):
 rec=state.get('jobs',{}).get(job['name'],{})
 if rec.get('status')!='COMPLETE':return None
 path=Path(rec['attempt_dir'])/'job.json';actual=read(path);summary=read(Path(actual['out'])/'summary.json')
 if not summary.get('complete') or summary.get('episodes')!=len(actual['tasks'])*len(actual['episodes']):return None
 return actual

def source_inventory(job):
 path=OUT/'sources'/(job['name']+'.json')
 if path.exists():return path
 root=Path(job['out']);files=[root/'summary.json',root/'spec.json',root/'BATCH_LAUNCH.json']+list(root.glob('server*_ready.json'))+list(root.glob('*/episode*/result.json'))
 if job['kind']=='e0':files+=list(root.glob('*/episode*/expert.pkl'))+list(root.glob('*/episode*/*.npz'))+[root/'EXPERT_PANEL_BINDING.json',root/'expert_pairing.json']
 files+= [Path(__file__),EVAL/'six_panel_report_20261027_r2.py',EVAL/'e0_v11.py']
 once(path,dict(job=job,sha256={str(p):sha(p) for p in files},utc=now()));return path

def check_pair_protocol(jobs):
 launch=[]
 for job in jobs:
  if job['batch_id']!='h20_cfgscan_20261031_v1' or job['machine']!='h20-4':raise ValueError('Cross-batch or cross-machine comparison forbidden')
  root=Path(job['out']);r=read(root/'BATCH_LAUNCH.json');s=read(root/'spec.json');launch.append(r)
  if r.get('batch_id')!=job['batch_id'] or r.get('machine')!='h20-4' or r.get('sims_per_gpu')!=2 or str(r.get('OMP_NUM_THREADS'))!='8':raise ValueError('Actual launch protocol differs')
  if s.get('replicate',0)!=job['replicate'] or s.get('execute')!=25:raise ValueError('Noise/execution protocol differs')
  ready=list(root.glob('server*_ready.json'));vals={(read(p)['metadata'].get('horizon'),read(p)['metadata'].get('denoise_steps')) for p in ready}
  if vals!={(50,10)}:raise ValueError('Sampler horizon/denoising differs')
  if job['kind']=='e0':
   from e0_fixed_panel_contract_20261031 import validate_copied
   if read(root/'EXPERT_PANEL_BINDING.json')!=job['expert_panel']:raise ValueError('Fixed expert source identity differs')
   validate_copied(job['expert_panel'],root,job['tasks'],job['episodes'])
 if len({r['hostname'] for r in launch})!=1:raise ValueError('Mixed physical hosts')

def whole_stats(groups,names):
 import e0_v11 as e0
 import six_panel_report_20261027_r2 as six
 maps=[]
 for group in groups:
  rows={}
  for job in group:
   for task in job['tasks']:
    for ep in job['episodes']:
     key=(task,ep);row=read(Path(job['out'])/task/f'episode{ep:03d}'/'result.json')
     if key in rows or not row.get('complete'):raise ValueError('Duplicate/incomplete whole scene')
     rows[key]=row
  maps.append(rows)
 if any(set(x)!=set(maps[0]) for x in maps):raise ValueError('Whole coverage differs')
 for key in maps[0]:
  for row in maps[1:]:
   if any(row[key].get(k)!=maps[0][key].get(k) for k in ('seed','language','execute','arm','variant','replicate')):raise ValueError('Whole input protocol differs')
 return six.named_stats(e0.paired_stats(sorted(maps[0]),maps,lambda r:bool(r['success'])),names)

def e0_two_reps(groups,names):
 import e0_v11 as e0
 import six_panel_report_20261027_r2 as six
 calibration=e0.OUT/'b0_grasp_p90.json'
 if not calibration.exists():raise ValueError('Frozen calibration missing; do not regenerate')
 thresholds=e0.calibration();expert=e0.expert_outcomes([e0.EXPERT_RUN]);p90={task:row['p90'] for task,row in thresholds['tasks'].items()};arms=[];diagnostics=[]
 for group in groups:
  merged={};diags=[]
  for job in group:
   data,diag=e0.load(job['name'],expert,p90)
   if diag['missing_npz'] or diag['empty_traces'] or diag['skipped_scenes']:raise ValueError('E0 traces or scene coverage incomplete')
   for key,value in data.items():merged[(*key,job['replicate'])]=value
   diags.append(diag)
  arms.append(merged);diagnostics.append(diags)
 if any(set(a)!=set(arms[0]) for a in arms):raise ValueError('Two-rep E0 raw coverage differs')
 detail=e0.build_report(names,arms,diagnostics,thresholds,False)
 if detail['paired_caption_or_frames_mismatches']:raise ValueError('Two-rep E0 captions/frames differ')
 panels={label:six.named_stats(detail['cells'].get(cell),names) for label,cell in six.FIELDS.items()}
 kept=[k for k in sorted(arms[0]) if not any(a[k]['trivial'] for a in arms)]
 remaining=[k for k in kept if k[3]=='motion' and arms[0][k]['motion_pair']!='grasp->push']
 panels['remaining_motion']=six.named_stats(e0.paired_stats(remaining,arms,lambda r:r['motion_follow']),names);panels['all_motion_secondary']=six.named_stats(detail['cells'].get('motion/judged_follow'),names)
 return dict(status='COMPLETE',names=names,panels=panels,motion_by_pair={k.split('/')[1]:six.named_stats(v,names) for k,v in detail['cells'].items() if k.startswith('motion/') and k.endswith('/judged_follow') and len(k.split('/'))==3},statistics=detail['statistics'],note='rep0+rep1 clustered jointly by original(task,episode); do not treat two noises as independent scenes',sign_test_caution='Row sign-test values are descriptive; repeated noise/steps are correlated',excluded_trivial=detail['excluded_trivial'])

def selection_from_reports(e0,whole,names,scales):
 scores=[]
 for name,scale in zip(names,scales):
  arm=e0['panels']['arm'];push=e0['panels']['grasp_push'];score=arm['successes'][name]+push['successes'][name]
  scores.append(dict(name=name,scale=scale,arm=arm['successes'][name],arm_n=arm['n'],grasp_push=push['successes'][name],grasp_push_n=push['n'],score=score,whole=whole['successes'][name],whole_n=whole['n'],whole_delta=whole['delta_vs_first'][name],eligible=scale>1 and whole['delta_vs_first'][name]>=-0.05-1e-12))
 eligible=[r for r in scores if r['eligible']];winner=max(eligible,key=lambda r:(r['score'],-r['scale'])) if eligible else None
 return dict(status='SELECTED' if winner else 'NO_ELIGIBLE',winner=winner,candidates=scores,rule='Among scale>1 with whole160 delta>=-5pp: maximize arm successes + grasp_push successes on shared paired panels; tie -> weaker scale')

def make_phase2(group,decision,phase1):
 if decision['status']!='SELECTED':return []
 scale=decision['winner']['scale'];jobs=[]
 for value in (1.0,scale):
  for kind in ('e0','e1'):
   base=next(j for j in phase1 if j['model_group']==group and j['guidance_scale']==value and j['kind']==kind);j=copy.deepcopy(base);name=base['name'].removesuffix('_r0')+('_r1' if kind=='e0' else '_screen2');j.update(name=name,out=str(ROOT/'eval/results'/name),phase=2,replicate=1 if kind=='e0' else 0,panel='original' if kind=='e0' else 'screen2',episodes=list(range(20)) if kind=='e0' else list(range(20,40)),wait_original_drop15=False,schedule_priority=[3,0 if group=='fm42' else 1 if group=='fm43' else 2,0 if value==1 else 1,0 if kind=='e0' else 1],selected_from=str(OUT/'decisions'/(group+'.json')));jobs.append(j)
 return jobs

def stage1(group,basejobs,state):
 target=OUT/'stage1'/(group+'.json');decisionpath=OUT/'decisions'/(group+'.json')
 if decisionpath.exists() and (target.exists() or read(decisionpath).get('status')=='TECHNICAL_REPORT_FAILURE'):return read(decisionpath)
 groupjobs=[j for j in basejobs if j['model_group']==group];actual=[actual_job(j,state) for j in groupjobs]
 statuses={j['name']:state.get('jobs',{}).get(j['name'],{}).get('status','WAIT') for j in groupjobs}
 if all(v in ('COMPLETE','FAILED') for v in statuses.values()) and 'FAILED' in statuses.values():return once(decisionpath,dict(status='TECHNICAL_REPORT_FAILURE',group=group,utc=now(),job_status=statuses,reason='One or more evaluations failed; not a scientific failure'))
 if any(j is None for j in actual):return None
 check_pair_protocol(actual);import six_panel_report_20261027_r2 as six
 e0jobs=sorted([j for j in actual if j['kind']=='e0'],key=lambda j:j['guidance_scale']);wholejobs=sorted([j for j in actual if j['kind']=='e1'],key=lambda j:j['guidance_scale']);names=[j['case'] for j in e0jobs]
 raw,detail=six.six_e0([j['name'] for j in e0jobs])
 if raw['status']!='COMPLETE':raise ValueError('Four-way fixed-panel E0 not complete')
 raw['actual_run_names']=raw['names'];raw['names']=names
 for panel in list(raw['panels'].values())+list(raw['motion_by_pair'].values()):
  for key in ('means','ci95','delta_vs_first','delta_ci95','wins_losses','sign_p','successes'):
   if isinstance(panel.get(key),dict):panel[key]={name:panel[key][j['name']] for name,j in zip(names,e0jobs)}
 e0=raw;whole=whole_stats([[j] for j in wholejobs],names);decision=selection_from_reports(e0,whole,names,[j['guidance_scale'] for j in e0jobs]);sources=[str(source_inventory(j)) for j in actual]
 report=dict(status='COMPLETE',utc=now(),machine='h20-4',batch_id='h20_cfgscan_20261031_v1',group=group,jobs=actual,e0=e0,whole160=whole,selection=decision,source_inventories=sources,selection_is_exploratory=True)
 once(target,report);once(decisionpath,dict(decision,group=group,utc=now(),report=str(target),report_sha256=sha(target)))
 for name,j in zip(names,e0jobs):
  cells=e0['panels'];panels={k:f"{cells[v]['successes'][name]}/{cells[v]['n']}" for k,v in {'arm':'arm','object':'object_endpoint','push':'grasp_push','remaining':'remaining_motion','step':'step'}.items()}
  entry=dict(evaluation_id='cfgscan/'+group+'/'+name+'/phase1',name=name+' / CFG scan stage1',status='MATCHED_PHASE1_COMPLETE',seed=j['training_seed'],eval_machine='h20-4',eval_batch='h20_cfgscan_20261031_v1',eval_set_n='E0 fixed160 rep0; standard original160; shared paired eligibility',panels=panels,whole=f"{whole['successes'][name]}/160",verdict='All candidate results retained; selection follows registered raw-count sum and whole constraint',sources=[str(target)],observed_utc=now());write_entry(group+'_'+name+'_phase1',entry)
 return read(decisionpath)

def phase2(group,decision,basejobs,alljobs,state):
 target=OUT/'phase2'/(group+'.json')
 if target.exists():return read(target)
 if decision['status']!='SELECTED':
  report=once(target,dict(status=decision['status'],group=group,utc=now(),passed=False,reason='No stage1 selected candidate; no confirmation claim'))
  write_entry(group+'_no_confirmation',dict(evaluation_id='cfgscan/'+group+'/selection',name=group+' CFG selection',status=decision['status'],seed=42 if group!='fm43' else 43,eval_machine='h20-4',eval_batch='h20_cfgscan_20261031_v1',verdict=report['reason'],sources=[str(target),str(OUT/'decisions'/(group+'.json'))],observed_utc=now()));return report
 scale=decision['winner']['scale'];chosen=[j for j in alljobs if j['model_group']==group and j['guidance_scale'] in (1.0,scale)];actual=[actual_job(j,state) for j in chosen]
 statuses={j['name']:state.get('jobs',{}).get(j['name'],{}).get('status','WAIT') for j in chosen}
 if len(chosen)==8 and all(v in ('COMPLETE','FAILED') for v in statuses.values()) and 'FAILED' in statuses.values():return once(target,dict(status='TECHNICAL_REPORT_FAILURE',group=group,utc=now(),job_status=statuses,reason='Confirmation evaluation technical failure; not a behavioral failure',passed=False))
 if any(j is None for j in actual):return None
 check_pair_protocol(actual);groupsE=[];groupsW=[];names=[]
 for value in (1.0,scale):
  own=[j for j in actual if j['guidance_scale']==value];names.append(own[0]['case']);groupsE.append(sorted([j for j in own if j['kind']=='e0'],key=lambda j:j['replicate']));groupsW.append(sorted([j for j in own if j['kind']=='e1'],key=lambda j:j['panel']))
  if len(groupsE[-1])!=2 or len(groupsW[-1])!=2:return None
 e0=e0_two_reps(groupsE,names);whole=whole_stats(groupsW,names);assert whole['n']==320
 b,c=names;score={name:e0['panels']['arm']['successes'][name]+e0['panels']['grasp_push']['successes'][name] for name in names};delta=score[c]-score[b];passed=delta>0 and whole['delta_vs_first'][c]>=-0.05-1e-12
 report=dict(status='COMPLETE',utc=now(),machine='h20-4',batch_id='h20_cfgscan_20261031_v1',group=group,selected_scale=scale,e0_two_reps=e0,whole320=whole,score_success_counts=score,combined_follow_delta_count=delta,passed_registered_point_criteria=passed,jobs=actual,source_inventories=[str(source_inventory(j)) for j in actual],inference='Single-seed exploration' if group=='drop42' else 'One training-seed confirmation result; requires both FM seeds',ci_caution='Point-rule PASS does not prove non-inferiority; report paired whole320 CI and E0 scene-cluster CI')
 once(target,report);cells=e0['panels'];panels={k:f"{cells[v]['successes'][c]}/{cells[v]['n']}" for k,v in {'arm':'arm','object':'object_endpoint','push':'grasp_push','remaining':'remaining_motion','step':'step'}.items()};write_entry(group+'_phase2',dict(evaluation_id='cfgscan/'+group+'/phase2',name=group+' selected CFG / two-noise E0 + whole320',status='MATCHED_PHASE2_COMPLETE',seed=groupsE[0][0]['training_seed'],eval_machine='h20-4',eval_batch='h20_cfgscan_20261031_v1',eval_set_n='E0 rep0+rep1 same160 scenes; whole original160+screen2 160 unique scenes',panels=panels,whole=f"{whole['successes'][c]}/320",verdict='Registered point criteria '+('PASS' if passed else 'FAIL')+'; paired CI in source; drop is single-seed exploration',sources=[str(target)],observed_utc=now()))
 return report

def tick():
 OUT.mkdir(exist_ok=True,parents=True);basejobs=read(HERE/'REGISTRY.json')['jobs'];state=read(WORK/'state.json');reportstate=read(WORK/'report_select.json',dict(groups={}));reportstate.update(pid=os.getpid(),heartbeat_utc=now(),status='RUNNING');atomic(WORK/'report_select.json',reportstate)
 # Every raw attempt, including failures, receives an append-only local ledger entry.
 for p in sorted((WORK/'report_tasks').glob('*.json')):
  key='terminal_'+p.stem;dest=HERE/'ledger_entries'/(key+'.json')
  if dest.exists():continue
  task=read(p);registry=read(task['registry']);job=registry['jobs'][0];summary=read(Path(job['out'])/'summary.json');receipt=OUT/'terminal'/(p.stem+'.json');once(receipt,dict(task=task,job=job,summary=summary,utc=now()))
  write_entry(key,dict(evaluation_id=job['name'],name=job['name'],status=task['status'],seed=job['training_seed'],eval_machine='h20-4',eval_batch=job['batch_id'],eval_set_n=f"{summary.get('episodes',0)}/{len(job['tasks'])*len(job['episodes'])} scenes",whole=f"{summary.get('successes',0)}/{summary.get('episodes',0)}" if job['kind']=='e1' else 'E0 raw successes are not following metrics; matched report follows',verdict='Technical/raw completion status; no scientific promotion from raw summary',sources=[str(receipt)],observed_utc=now()))
 decisions={}
 for group in ('fm42','fm43','drop42'):
  try:
   value=stage1(group,basejobs,state)
   if value:decisions[group]=value;reportstate['groups'][group]=dict(stage1=value['status'])
  except Exception:
   old=reportstate['groups'].setdefault(group,{});old['report_failures']=old.get('report_failures',0)+1;err=OUT/'errors'/(group+'_stage1_'+str(time.time_ns())+'.json');once(err,dict(error=traceback.format_exc(),utc=now()));old['last_error']=str(err)
   if old['report_failures']>=3:
    value=once(OUT/'decisions'/(group+'.json'),dict(status='TECHNICAL_REPORT_FAILURE',group=group,report_errors=old,last_error=str(err)));decisions[group]=value
  reportstate['heartbeat_utc']=now();atomic(WORK/'report_select.json',reportstate)
 # Cumulative immutable phase2 registry and atomic pointer; no extra GPU controller.
 p2=[j for group,value in decisions.items() for j in make_phase2(group,value,basejobs)];registry=dict(batch_id='h20_cfgscan_20261031_v1',machine='h20-4',jobs=p2);encoded=json.dumps(registry,sort_keys=True).encode();digest=hashlib.sha256(encoded).hexdigest();path=HERE/'phase2_registries'/('selection_'+digest+'.json');once(path,registry)
 atomic(HERE/'PHASE2_READY.json',dict(registry=str(path),sha256=sha(path),selection_complete=len(decisions)==3,decisions={g:str(OUT/'decisions'/(g+'.json')) for g in decisions},updated_utc=now()))
 alljobs=basejobs+p2;final={}
 for group,value in decisions.items():
  try:
   result=phase2(group,value,basejobs,alljobs,state)
   if result:final[group]=result;reportstate['groups'][group]['phase2']=result['status']
  except Exception:
   err=OUT/'errors'/(group+'_phase2_'+str(time.time_ns())+'.json');once(err,dict(error=traceback.format_exc(),utc=now()));reportstate['groups'][group]['phase2_error']=str(err)
   rec=reportstate['groups'][group];rec['phase2_report_failures']=rec.get('phase2_report_failures',0)+1
   if rec['phase2_report_failures']>=3:final[group]=once(OUT/'phase2'/(group+'.json'),dict(status='TECHNICAL_REPORT_FAILURE',group=group,utc=now(),last_error=str(err),passed=False))
 if 'fm42' in final and 'fm43' in final:
  confirmed=all(final[g].get('passed_registered_point_criteria',False) for g in ('fm42','fm43'))
  report=once(OUT/'FM_TWO_SEED_DECISION.json',dict(status='REGISTERED_POINT_CRITERIA_PASS' if confirmed else 'NOT_CONFIRMED',utc=now(),seeds={g:final[g] for g in ('fm42','fm43')},scale_policy='seed-specific strength selected by the prespecified rule; report both strengths; this is not a claim of one fixed gamma replicating if they differ',confidence_intervals_must_be_reported=True,drop_not_included=True))
  write_entry('fm_two_seed_final',dict(evaluation_id='cfgscan/FM_two_seed',name='CFG selection procedure / FM s42+s43',status=report['status'],eval_machine='h20-4',eval_batch='h20_cfgscan_20261031_v1',seed='42+43',eval_set_n='Both within-seed paired confirmations; no cross-seed scene mixing',whole='See each seed whole320 paired CI',verdict=report['scale_policy'],sources=[str(OUT/'FM_TWO_SEED_DECISION.json')],observed_utc=now()))
 done=len(final)==3;reportstate.update(heartbeat_utc=now(),status='COMPLETE' if done else 'RUNNING');atomic(WORK/'report_select.json',reportstate)
 if done:once(WORK/'REPORT_COMPLETE.json',dict(utc=now(),status='COMPLETE',groups=list(final)));return True
 return False

def main():
 WORK.mkdir(exist_ok=True,parents=True)
 with (WORK/'report_select.lock').open('a') as guard:
  fcntl.flock(guard,fcntl.LOCK_EX|fcntl.LOCK_NB);deadline=time.monotonic()+72*3600
  while time.monotonic()<deadline:
   try:
    if tick():return 0
   except Exception:
    once(OUT/'errors'/('reporter_'+str(time.time_ns())+'.json'),dict(error=traceback.format_exc(),utc=now()))
   time.sleep(60)
  atomic(WORK/'REPORT_DEADLINE.json',dict(status='FINITE_72H_LIMIT',utc=now()));return 5
if __name__=='__main__':raise SystemExit(main())
