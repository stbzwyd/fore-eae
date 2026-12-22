"""Independent immutable 320-scene and two-replicate follow-up reports."""
import fcntl,os,sys,time,traceback
os.environ['CUDA_VISIBLE_DEVICES']='';os.environ['JAX_PLATFORMS']='cpu'
from followup_core import *
sys.path.insert(0,str(E/'eval'))
import evaluation_terminal_report_20261030 as terminal
import results_ledger_20261030 as ledger

def report_index():
 out={}
 for path in (REPORTS/'singles').glob('*.json'):
  v=read(path);j=v.get('job',{})
  if j.get('batch_id')!=BATCH:continue
  key=(j['case'],j['kind'],j['panel'],j['replicate'])
  if key in out and out[key][1]['job']['name']!=j['name']:raise ValueError('Ambiguous actual report selection '+str(key))
  out[key]=(path,v)
 return out

def expected():
 out={}
 for group in ['I1','I2']:
  sel=read(R/'selections'/(group+'.json'))
  if sel.get('selected'):out[sel['selected']['case']]=group
 for arm,case in [('C','keepfm42'),('D','presshalf43')]:
  if read(R/'training'/arm/'train/TERMINAL.json').get('status')=='COMPLETE':out[case]=arm
 return out

def one_case(case,kind,index):
 path=R/'aggregate'/(case+'.json')
 if path.exists():return read(path)
 seed=42 if kind in ('I1','C') else 43;base='fm'+str(seed);required=[]
 for c in [base,case]:
  required += [(c,'e1',p,0) for p in ['original','screen2']]+[(c,'e0','original',r) for r in [0,1]]
 if any(k not in index for k in required):return None
 sources={str(index[k][0]):sha(index[k][0]) for k in required}
 jobs={c:[index[(c,'e1',p,0)][1]['job'] for p in ['original','screen2']] for c in [base,case]}
 for values in jobs.values():
  if {j['batch_id'] for j in values}!={BATCH} or {j['machine'] for j in values}!={'a100-3'}:raise ValueError('Cross batch/machine aggregate')
 whole=terminal.whole_pair(jobs[base],jobs[case]);panels={}
 for label,key,verb in [('arm','arm',False),('push','grasp_push',False),('step','step',False),('press_raise','press->raise',True)]:
  byrep=[]
  for rep in [0,1]:
   counts={};bv=index[(base,'e0','original',rep)][1];mv=index[(case,'e0','original',rep)][1]
   pair_path=REPORTS/'pairs'/(mv['job']['name']+'__vs__'+bv['job']['name']+'.json')
   if not pair_path.exists():return None
   paired=read(pair_path);sources[str(pair_path)]=sha(pair_path)
   cell=paired['result']['motion_by_pair' if verb else 'panels'][key]
   if cell.get('status')!='COMPLETE':raise ValueError('Incomplete paired E0 cell')
   counts[base]=cell['successes'][bv['job']['name']];counts[case]=cell['successes'][mv['job']['name']]
   byrep.append(dict(rep=rep,n=cell['n'],counts=counts,delta=(counts[case]-counts[base])/cell['n']))
  n=sum(r['n'] for r in byrep);summed={c:sum(r['counts'][c] for r in byrep) for c in [base,case]}
  panels[label]=dict(n=n,counts=summed,delta=(summed[case]-summed[base])/n,reps=byrep,statistics='descriptive pooled rep counts; repeated scenes are not independent samples; per-rep paired bootstrap in source reports')
 delta=whole['delta_vs_first'][case]
 criteria={'whole320_drop_le5pp':delta>=-.05-1e-12}
 if kind in ('I1','C'):criteria.update(arm_gain_ge5pp=panels['arm']['delta']>=.05-1e-12,original_step_drop_le5pp=panels['step']['delta']>=-.05-1e-12)
 else:criteria.update(press_raise_positive=panels['press_raise']['delta']>0,push_drop_le5pp=panels['push']['delta']>=-.05-1e-12)
 value=dict(status='PASS_REGISTERED' if all(criteria.values()) else 'FAIL_REGISTERED',utc=now(),case=case,kind=kind,training_seed=seed,batch_id=BATCH,machine='a100-3',baseline=base,whole320=whole,e0_two_noise_reps=panels,criteria=criteria,source_sha256=sources,limitation='Single training seed, exploration/retention test. No two-training-seed generalization claim.',stage1_selection_reuse='Original160 contributed to alpha selection; screen2 is additional validation; do not label full320 entirely held out')
 if kind=='I1':
  comparator=[index.get(('e4w002',k,'original',0)) for k in ['e0','e1']]
  if all(comparator):
   e,w=[item[1] for item in comparator];m=index[(case,'e0','original',0)][1];mw=index[(case,'e1','original',0)][1]
   ec=e['result']['panels']['arm'];mc=m['result']['panels']['arm'];ed=ec['successes'][e['job']['name']];md=mc['successes'][m['job']['name']]
   value['same_batch_E4w002_stage1_comparison']=dict(arm_counts=[ed,md],arm_n=[ec['n'],mc['n']],whole_counts=[w['result']['successes'],mw['result']['successes']],both_strictly_higher=md>ed and mw['result']['successes']>w['result']['successes'],scope='original160/rep0 only; selection-stage descriptive frontier comparison')
 once(path,value);ledger.append([dict(evaluation_id='afollow_aggregate_'+case,name=case+' matched320 + two E0 noise reps',status=value['status'],seed=seed,eval_machine='a100-3',eval_batch=BATCH,eval_set_n='320 paired whole scenes; two E0 noise reps',whole=f"{whole['successes'][base]} -> {whole['successes'][case]} / {whole['n']}; delta={delta:+.6f}",panels={x:str(panels[x]) for x in ['arm','push','step']},verdict=str(criteria),sources=[str(path)])]);return value

def cycle():
 wanted=expected();idx=report_index();done=[];errors=[]
 for case,kind in wanted.items():
  try:
   v=one_case(case,kind,idx)
   if v:done.append(case)
  except Exception:errors.append(dict(case=case,error=traceback.format_exc()))
 terminal=read(R/'EVALS_TERMINAL.json')
 if terminal:
  incomplete=[c for c in wanted if c not in done]
  # Give the primary reporter a bounded chance after all native jobs terminate.
  first=once(R/'aggregate/ALL_EVAL_TERMINAL_SEEN.json',dict(epoch=time.time(),utc=now()))
  if not incomplete or time.time()-first['epoch']>1800:
   for c in incomplete:
    once(R/'aggregate'/(c+'_TECHNICAL_INCOMPLETE.json'),dict(status='TECHNICAL_INCOMPLETE',utc=now(),case=c,errors=errors,terminal_jobs=terminal,science_verdict=None))
   once(R/'aggregate/COMPLETE.json',dict(status='COMPLETE' if not incomplete else 'COMPLETE_WITH_TECHNICAL_GAPS',utc=now(),complete_cases=done,incomplete=incomplete,errors=errors));return True
 atomic(R/'aggregate/heartbeat.json',dict(utc=now(),pid=os.getpid(),wanted=wanted,completed=done,errors=errors));return False

def main():
 (R/'aggregate').mkdir(parents=True,exist_ok=True)
 with (R/'aggregate/worker.lock').open('a') as f:
  fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB);deadline=time.monotonic()+14*86400
  while time.monotonic()<deadline:
   try:
    if cycle():return
   except Exception:atomic(R/'aggregate/last_error.json',dict(utc=now(),error=traceback.format_exc()))
   time.sleep(90)
if __name__=='__main__':main()
