"""Pure/stdlib selection and immutable admission helpers for finite follow-up."""
import datetime,fcntl,hashlib,json,os,uuid
from pathlib import Path
E=Path(__file__).resolve().parents[2];Q=E/'eval/a100_eval_20261030';HERE=Path(__file__).resolve().parent
R=E/'validation/four_tweaks_20261031/followup';REPORTS=E/'validation/four_tweaks_20261031/reports'
BATCH='a100_interp_20261031_v1';PY='/data/yandong.wang/workspace/shared/envs/openpi-fore-v2/bin/python'
NAMES={'C':'explore_e4_w01_keepfm_s42','D':'motiona100_20261031_v2_push_presshalf_s43'}
def now():return datetime.datetime.now(datetime.timezone.utc).isoformat()
def read(p,default=None):
 try:return json.loads(Path(p).read_text())
 except FileNotFoundError:return {} if default is None else default
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def atomic(p,v):
 p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);t=p.with_name(p.name+'.'+uuid.uuid4().hex+'.tmp');t.write_text(json.dumps(v,indent=2)+'\n');os.replace(t,p)
def once(p,v):
 p=Path(p);p.parent.mkdir(parents=True,exist_ok=True)
 if p.exists():return read(p)
 with p.open('x') as f:json.dump(v,f,indent=2);f.write('\n');f.flush();os.fsync(f.fileno())
 return v
def registry():
 p=read(Q/'QUEUE_REVISION_CURRENT.json');f=Path(p['registry'])
 if sha(f)!=p['sha256']:raise ValueError('Queue SHA differs')
 return read(f)
def select(group,rows):
 # Rows contain same matched baseline deltas, expressed in fractions.
 eligible=[r for r in rows if r['whole_delta']>=-.05-1e-12 and (group=='I1' or r['push_delta']>=-.05-1e-12)]
 metric='arm_count' if group=='I1' else 'press_count'
 pick=min(eligible,key=lambda r:(-r[metric],r['alpha'])) if eligible else None
 return dict(status='SELECTED' if pick else 'NO_ELIGIBLE_ALPHA',group=group,rows=rows,selected=pick,tie_rule='smaller alpha; never observed p-values or future panels')
def append_jobs(jobs,reason,receipt):
 if read(HERE/'CANCEL_NEW_JOBS.json').get('new_gpu_work_allowed') is False:
  return {'status':'CANCELLED_BY_DECISION_20261105','jobs_added':0}
 with (Q/'queue_revision.lock').open('a') as f:
  fcntl.flock(f,fcntl.LOCK_EX);pointer=read(Q/'QUEUE_REVISION_CURRENT.json');old=registry();by={j['name']:j for j in old['jobs']};new=[]
  for j in jobs:
   if j['name'] in by:
    for k in ['case','kind','panel','replicate','batch_id','checkpoint']:
     if by[j['name']].get(k)!=j.get(k):raise ValueError('Conflicting existing job identity '+j['name'])
   else:new.append(j)
  if new:
   old=dict(old,parent_registry=pointer['registry'],parent_sha256=pointer['sha256'],created_utc=now(),reason=reason,jobs=old['jobs']+new)
   path=Q/('queue_revision_followup_'+str(__import__('time').time_ns())+'.json');once(path,old)
   pointer=dict(registry=str(path),sha256=sha(path),created_utc=now(),reason=reason);atomic(Q/'QUEUE_REVISION_CURRENT.json',pointer)
  return once(receipt,dict(status='ADMITTED' if new else 'ALREADY_ADMITTED',utc=now(),jobs=[j['name'] for j in jobs],added=[j['name'] for j in new],registry=pointer,reason=reason))
def stage1_jobs():return [j for j in registry()['jobs'] if j.get('batch_id')==BATCH and j['name'].startswith('ainterp_20261031_')]
def base_template(case,kind):
 matches=[j for j in stage1_jobs() if j['case']==case and j['kind']==kind]
 if len(matches)!=1:raise ValueError('Need unique first-stage template '+case+kind)
 return matches[0]
def followup_job(case,seed,checkpoint,kind,panel,rep,offset,proofs=None):
 basecase='fm43' if seed==43 else 'fm42';j=dict(base_template(basecase,kind));suffix='r'+str(rep) if kind=='e0' else panel
 name=f'afollow_20261031_{kind}_{case}_{suffix}'
 j.update(name=name,case=case,training_seed=seed,checkpoint=checkpoint,out=str(E/'eval/results'/name),panel=panel,replicate=rep,
          port_base=61000+offset*10,schedule_group=20,schedule_order=offset,duplicate_pending_remote=False,
          baseline_reuse='Same A100 interpolation batch, unchanged FM checkpoint, same scenes/noise/protocol; no cross-machine/batch pooling')
 for key in ['interpolation_group','interpolation_alpha','checkpoint_layout']:j.pop(key,None)
 if proofs is not None:j['checkpoint_evidence']=proofs
 if kind=='e1':j['panel_episode_count']=20
 return j

def phase2_jobs(selection):
 chosen=selection.get('selected')
 if not chosen:return []
 case=chosen['case'];seed=42 if selection['group']=='I1' else 43;base='fm'+str(seed);out=[]
 for c in [base,case]:
  for kind,panel,rep in [('e0','original',1),('e1','screen2',0)]:
   src=base_template(c,kind);offset=(0 if seed==42 else 10)+(0 if c==base else 2)+(0 if kind=='e0' else 1)
   j=followup_job(c,seed,src['checkpoint'],kind,panel,rep,offset,src['checkpoint_evidence'])
   for k in ['checkpoint_layout','interpolation_alpha','interpolation_group']:
    if k in src:j[k]=src[k]
   j.update(queue_disabled=True,continuation_hold='HOLD_UNTIL_CD_TRAIN_TERMINAL')
   out.append(j)
 return out

def release_phase2():
 with (Q/'queue_revision.lock').open('a') as f:
  fcntl.flock(f,fcntl.LOCK_EX);pointer=read(Q/'QUEUE_REVISION_CURRENT.json');old=registry();changed=[];jobs=[]
  for j in old['jobs']:
   if j.get('continuation_hold')=='HOLD_UNTIL_CD_TRAIN_TERMINAL' and j.get('queue_disabled'):
    j=dict(j,queue_disabled=False,continuation_hold='RELEASED_CD_TRAIN_TERMINAL');changed.append(j['name'])
   jobs.append(j)
  if changed:
   value=dict(old,jobs=jobs,parent_registry=pointer['registry'],parent_sha256=pointer['sha256'],created_utc=now(),reason='C/D train stages terminal; release registered A phase2')
   path=Q/('queue_revision_phase2_release_'+str(__import__('time').time_ns())+'.json');once(path,value)
   pointer=dict(registry=str(path),sha256=sha(path),created_utc=now(),reason=value['reason']);atomic(Q/'QUEUE_REVISION_CURRENT.json',pointer)
  return once(R/'admissions/PHASE2_RELEASE.json',dict(status='RELEASED',utc=now(),jobs=changed,registry=pointer))

def cd_jobs(arm,proof):
 seed=42 if arm=='C' else 43;case='keepfm42' if arm=='C' else 'presshalf43';base='fm'+str(seed);out=[]
 # Reuse baseline rep0/original160 from this A batch; add baseline rep1/screen2 if absent.
 for kind,panel,rep,off in [('e0','original',1,0),('e1','screen2',0,1)]:
  src=base_template(base,kind);out.append(followup_job(base,seed,src['checkpoint'],kind,panel,rep,(0 if seed==42 else 10)+off,src['checkpoint_evidence']))
 for idx,(kind,panel,rep) in enumerate([('e0','original',0),('e0','original',1),('e1','original',0),('e1','screen2',0)]):
  out.append(followup_job(case,seed,proof['checkpoint'],kind,panel,rep,(20 if arm=='C' else 30)+idx,[dict(path=proof['proof_path'],sha256=proof['proof_sha256'])]))
 return out
