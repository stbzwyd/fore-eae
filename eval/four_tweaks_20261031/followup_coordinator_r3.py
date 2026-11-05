"""Finite A phase2 -> C/D training -> matched evaluations; never interrupts jobs."""
import argparse,fcntl,json,os,shutil,socket,subprocess,sys,time,traceback
from pathlib import Path
from followup_core import *
sys.path.insert(0,str(E/'eval'))
from g4_keeper import identity,same_process
TERMINAL={'COMPLETE','FAILED'}

def emit(key,summary,status='RECORDED',seed='not applicable'):
 path=R/'events'/f'{key}.json';once(path,dict(utc=now(),key=key,status=status,summary=summary))
 import results_ledger_20261030 as ledger
 ledger.append([dict(evaluation_id='four_tweaks_followup_'+key,name=key,status=status,seed=seed,eval_machine='a100-3',eval_batch=BATCH,eval_set_n='finite continuation; not a new behavior result',verdict=summary,sources=[str(path)])])
 lock=E/'validation/g4_weekend_monitor/progress.lock';lock.parent.mkdir(parents=True,exist_ok=True)
 marker='<!-- four-tweaks-followup-'+key+' -->'
 with lock.open('a') as f:
  fcntl.flock(f,fcntl.LOCK_EX)
  p=E/'docs/G4_PROGRESS.md'
  if marker not in p.read_text():
   with p.open('a') as out:out.write('\n\n### Four-tweaks automatic continuation '+now()+'\n\n'+marker+'\n\n'+summary+'\n')

def single(job):
 state=read(Q/'runtime/state.json');rec=state.get('jobs',{}).get(job['name'],{});actual=read(Path(rec.get('attempt_dir','/missing'))/'job.json') or job
 p=REPORTS/'singles'/(actual['name']+'.json');v=read(p)
 if v and all(v['job'].get(k)==job.get(k) for k in ('case','checkpoint','batch_id','kind','panel','replicate')):return p,v
 return None,None

def paired_rows(group, paired):
 seed=42 if group=='I1' else 43;base='fm'+str(seed);prefix='i1' if group=='I1' else 'i2';rows=[]
 for tag,alpha in [('030',.3),('050',.5),('070',.7)]:
  case=prefix+'a'+tag;e=paired[(case,'e0')];w=paired[(case,'e1')]
  for value in [e,w]:
   if value['baseline']['case']!=base or value['method']['case']!=case:raise ValueError('Pair case identity mismatch')
   if {value[x]['batch_id'] for x in ['baseline','method']}!={BATCH} or {value[x]['machine'] for x in ['baseline','method']}!={'a100-3'}:raise ValueError('Pair machine/batch differs')
  bn=e['baseline']['name'];mn=e['method']['name']
  def cell(key,verb=False):
   c=e['result']['motion_by_pair' if verb else 'panels'][key]
   if c.get('status')!='COMPLETE' or c['n']<=0:raise ValueError('Pair cell incomplete '+case+key)
   return c['successes'][mn],c['successes'][bn],c['n']
  arm,ba,n=cell('arm');push,bp,pn=cell('grasp_push');press,br,prn=cell('press->raise',True)
  whole=w['result']
  if whole.get('status')!='COMPLETE' or whole['n']!=160:raise ValueError('Paired original whole panel is not160')
  rows.append(dict(case=case,alpha=alpha,arm_count=arm,arm_baseline_count=ba,arm_n=n,arm_delta=(arm-ba)/n,
                   push_count=push,push_baseline_count=bp,push_n=pn,push_delta=(push-bp)/pn,
                   press_count=press,press_baseline_count=br,press_n=prn,press_delta=(press-br)/prn,
                   whole_count=whole['successes'][case],whole_delta=whole['delta_vs_first'][case]))
 if len({r['arm_n'] for r in rows})!=1 or len({r['press_n'] for r in rows})!=1:
  raise ValueError('Across-alpha eligible arm/press n differ: cannot rank raw counts')
 return rows

def selection(group):
 target=R/'selections'/(group+'.json')
 if target.exists():return read(target)
 seed=42 if group=='I1' else 43;prefix='i1' if group=='I1' else 'i2';cases=['fm'+str(seed)]+[prefix+'a'+a for a in ['030','050','070']]
 jobs=[j for j in stage1_jobs() if j['case'] in cases];state=read(Q/'runtime/state.json').get('jobs',{})
 if len(jobs)!=8 or any(state.get(j['name'],{}).get('status') not in TERMINAL for j in jobs):return None
 failed=[j['name'] for j in jobs if state[j['name']]['status']=='FAILED'];reports={};sources={};paired={}
 for j in jobs:
  p,v=single(j)
  if v:reports[(j['case'],j['kind'])]=v;sources[str(p)]=sha(p)
 missing=[j['name'] for j in jobs if (j['case'],j['kind']) not in reports]
 for case in cases[1:]:
  for kind in ['e0','e1']:
   if (case,kind) not in reports or (cases[0],kind) not in reports:continue
   m=reports[(case,kind)]['job'];b=reports[(cases[0],kind)]['job'];p=REPORTS/'pairs'/(m['name']+'__vs__'+b['name']+'.json')
   v=read(p)
   if v:paired[(case,kind)]=v;sources[str(p)]=sha(p)
   else:missing.append('paired:'+case+'/'+kind)
 if missing and not failed:
  marker=R/'report_wait'/f'{group}.json';start=once(marker,dict(first_missing_epoch=time.time(),missing=missing))
  heart=REPORTS/'heartbeat.json'
  if time.time()-start['first_missing_epoch']<1800 or not heart.exists() or time.time()-heart.stat().st_mtime>1200:return None
 if missing:
  result=dict(status='TECHNICAL_INCOMPLETE',group=group,selected=None,missing_reports=missing,failed_jobs=failed,
              interpretation='Missing paired data is not a scientific negative; terminal technical failures do not prohibit already authorized C')
 else:
  try:result=select(group,paired_rows(group,paired))
  except (KeyError,ValueError,TypeError,ZeroDivisionError) as error:
   result=dict(status='TECHNICAL_INCOMPLETE',group=group,selected=None,pair_contract_error=str(error),science_verdict=None)
 result.update(utc=now(),batch_id=BATCH,machine='a100-3',source_sha256=sources,selection_source='Same-batch paired common-eligible E0 counts and paired160 whole delta; never unpaired singles differences')
 once(target,result);emit(group+'_alpha_selection',json.dumps(result,ensure_ascii=False),result['status'],seed)
 return result

def set_drain(enabled):
 with (Q/'queue_revision.lock').open('a') as f:
  fcntl.flock(f,fcntl.LOCK_EX);path=Q/'SCHEDULER_POLICY_20261031.json';old=read(path)
  drain=old.get('training_drain',{})
  if drain.get('enabled')==enabled and drain.get('owner')=='four_tweaks_followup':return
  once(R/'policy_history'/('policy_'+str(time.time_ns())+'.json'),old)
  old['training_drain']=dict(enabled=enabled,training_started=False,owner='four_tweaks_followup',updated_utc=now(),scope='C/D finite eight-card training; existing jobs never interrupted')
  atomic(path,old)

def variant_done():
 pointer=read(E/'eval/variant_expand_20261031/ACTIVE.json')
 root=pointer.get('base') or pointer.get('validation_root') or pointer.get('root') or pointer.get('directory')
 if not root:return False,dict(reason='WAIT_VARIANT_ACTIVE_POINTER',pointer=pointer)
 base=Path(root);s=read(base/'campaign_state_r3.json');sup=read(base/'supervisor_state_r3.json');cmp=read(base/'COMPARISON_R2.json')
 # ACTIVE may provide exact current files, while preserving legacy naming.
 for key,dest in [('state','s'),('supervisor','sup'),('comparison','cmp')]:
  if isinstance(pointer.get(key),str):
   v=read(pointer[key])
   if dest=='s':s=v
   elif dest=='sup':sup=v
   else:cmp=v
 done=any(v.get('schedule_finished') is True and v.get('phase',v.get('status')) in ('COMPLETE','COMPLETE_WITH_ERRORS','COMPLETE_WITH_UNKNOWNS') for v in (s,sup,cmp))
 technical=sup.get('status')=='FAILED' and sup.get('attempt',-1)>=2
 live=[]
 for v in (s,sup):
  for k in ['child','server']:
   pin=v.get(k)
   if pin and same_process(pin,identity(pin['pid'])):live.append(pin)
 if done and not live:return True,dict(status='VARIANT_FINISHED',base=str(base),state=s,sup=sup)
 if technical and not live:
  emit('variant_terminal_technical','Active variant exhausted finite technical retries; original files preserved: '+str(base),'TECHNICAL_INCOMPLETE')
  return True,dict(status='VARIANT_TECHNICAL_TERMINAL',base=str(base),state=s,sup=sup)
 return False,dict(status='WAIT_VARIANT_TERMINAL',base=str(base),phase=s.get('phase'),supervisor=sup.get('status'),live=live)

def reserve():
 if socket.gethostname()!='deepx-a100-40g-3':raise ValueError('A100-3 only')
 if shutil.disk_usage(E).free<150*1024**3:return [],{'status':'WAIT_DISK_LT150G'}
 handles=[]
 try:
  paths=[E/'eval/g4_train_queue_state/a1003.lock']+[E/'validation/recovery_20261026'/f'gpu{i}.lock' for i in range(8)]
  for p in paths:
   p.parent.mkdir(parents=True,exist_ok=True);f=p.open('a');handles.append(f);fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
  rows=subprocess.check_output(['nvidia-smi','--query-gpu=index,uuid,memory.used,memory.total','--format=csv,noheader,nounits'],text=True,timeout=20)
  apps=subprocess.check_output(['nvidia-smi','--query-compute-apps=pid,gpu_uuid','--format=csv,noheader,nounits'],text=True,timeout=20)
  parsed=[[x.strip() for x in line.split(',')] for line in rows.splitlines()]
  if apps.strip() or len(parsed)!=8 or {int(x[0]) for x in parsed}!=set(range(8)) or any(int(x[2])>256 or int(x[3])<70000 for x in parsed):return [],dict(status='WAIT_ALL_EIGHT_GPUS_IDLE',rows=parsed,apps=apps)
  result=handles;handles=[];return result,dict(status='EIGHT_LOCKS_AND_GPUS_RESERVED',rows=parsed,apps=apps)
 except BlockingIOError:return [],{'status':'WAIT_ALL_EIGHT_COMMON_LOCKS'}
 finally:
  for f in handles:f.close()

def stage(arm,phase,locks):
 folder=R/'training'/arm/phase;terminal=read(folder/'TERMINAL.json')
 if terminal:return terminal
 started=read(folder/'SPAWN.json')
 if started:
  pin=started.get('child')
  if pin and same_process(pin,identity(pin['pid'])):return dict(status='RUNNING',child=pin)
  # A killed helper must not trigger an automatic new training attempt.
  terminal=once(folder/'TERMINAL.json',dict(status='FAILED',utc=now(),error='Owned helper exited without terminal receipt; no automatic training retry'))
  return terminal
 if not locks:return dict(status='WAIT_LOCKS')
 # Holding locks is not proof that the previous native process has exited:
 # a wrapper can die while its GPU child is still alive. Recheck every stage.
 raw=subprocess.check_output(['nvidia-smi','--query-gpu=index,memory.used','--format=csv,noheader,nounits'],text=True,timeout=20)
 apps=subprocess.check_output(['nvidia-smi','--query-compute-apps=pid,gpu_uuid','--format=csv,noheader,nounits'],text=True,timeout=20)
 rows=[[x.strip() for x in line.split(',')] for line in raw.splitlines()]
 if apps.strip() or len(rows)!=8 or any(int(x[1])>256 for x in rows):return dict(status='WAIT_PREVIOUS_GPU_PROCESS_EXIT',rows=rows,apps=apps)
 folder.mkdir(parents=True,exist_ok=True);cmd=['/usr/bin/python3','-B','-u',str(HERE/'train_stage.py'),'--arm',arm,'--phase',phase,'--folder',str(folder),'--lock-fds',','.join(str(f.fileno()) for f in locks)]
 with (folder/'stage.log').open('x') as log:
  child=subprocess.Popen(cmd,cwd=E,env=os.environ,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,start_new_session=True,pass_fds=tuple(f.fileno() for f in locks))
 once(folder/'SPAWN.json',dict(utc=now(),command=cmd,child=identity(child.pid)));emit(arm+'_'+phase+'_started',f'{arm} {phase} launched after I1/allA-terminal, variant-terminal, held9locks and idle8GPUs. folder={folder}','RUNNING',42 if arm=='C' else 43)
 return dict(status='RUNNING',child=identity(child.pid))

def once_cycle(state,locks):
 admission=read(E/'validation/four_tweaks_20261031/admission/ADMITTED.json')
 if not admission:return 'WAIT_A_ADMISSION',locks
 js=stage1_jobs()
 if len(js)!=22:raise ValueError('Expected exact22 A phase1 registrations')
 for group in ['I1','I2']:
  selected=selection(group)
  if selected:
   follow=phase2_jobs(selected)
   if follow:append_jobs(follow,'Registered '+group+' chosen alpha plus same-batch FM, rep1/screen2',R/'admissions'/(group+'_phase2.json'))
 evalstate=read(Q/'runtime/state.json').get('jobs',{});allterminal=all(evalstate.get(j['name'],{}).get('status') in TERMINAL for j in js)
 if not allterminal:return 'WAIT_ALL22_A_PHASE1_TERMINAL',locks
 if not (R/'selections/I1.json').exists() or not (R/'selections/I2.json').exists():return 'WAIT_A_SELECTION_REPORTS',locks
 # Once C/D stages have all reached terminal, never reacquire training resources.
 finished=all(read(R/'training'/a/'train/TERMINAL.json').get('status') in ('COMPLETE','FAILED','SKIPPED') for a in ['C','D'])
 if finished:
  for f in locks:f.close()
  locks=[];release_phase2();set_drain(False)
  for arm in ['C','D']:
   terminal=read(R/'training'/arm/'train/TERMINAL.json')
   if terminal['status']=='COMPLETE':
    p=Path(terminal['completion']);proof=read(p);proof.update(proof_path=str(p),proof_sha256=sha(p));append_jobs(cd_jobs(arm,proof),'Authorized '+arm+' matched E0rep0/1 + original/screen2; same A batch FM reused explicitly',R/'admissions'/(arm+'_eval.json'))
  pending=[]
  for p in (R/'admissions').glob('*.json'):pending+=read(p).get('jobs',[])
  pending=list(set(pending));live=read(Q/'runtime/state.json').get('jobs',{})
  if any(live.get(n,{}).get('status') not in TERMINAL for n in pending):return 'WAIT_PHASE2_AND_CD_EVALUATIONS',locks
  # Aggregator owns scientific 320-panel verdicts. Technical failures are terminal and retained.
  once(R/'EVALS_TERMINAL.json',dict(utc=now(),jobs={n:live[n]['status'] for n in pending}))
  agg=read(R/'aggregate/COMPLETE.json')
  if not agg:return 'WAIT_FINAL_AGGREGATES',locks
  with (Q/'queue_revision.lock').open('a') as f:
   fcntl.flock(f,fcntl.LOCK_EX);policy=read(Q/'SCHEDULER_POLICY_20261031.json');policy['defer_main_rest']=False;policy['four_tweaks_finished']=now();atomic(Q/'SCHEDULER_POLICY_20261031.json',policy)
  emit('finite_completed','A selections/phase2 and C/D finite sequence ended; all errors and negative results retained. main_rest480 released. See '+str(R),'COMPLETE')
  return 'COMPLETE',locks
 variant,info=variant_done();state['variant']=info
 if not variant:return 'WAIT_VARIANT_PRIORITY',locks
 set_drain(True)
 if not locks:
  # Adopt an already running helper without reacquiring its inherited locks.
  active=[]
  for arm in ['C','D']:
   for phase in ['smoke','train']:
    sp=read(R/'training'/arm/phase/'SPAWN.json');pin=sp.get('child')
    if pin and same_process(pin,identity(pin['pid'])):active.append((arm,phase,pin))
  if active:return 'TRAINING_ADOPTED_'+active[0][0]+'_'+active[0][1],locks
  locks,info=reserve();state['resources']=info
  if not locks:return info['status'],locks
 for arm in ['C','D']:
  for phase in ['smoke','train']:
   if phase=='train' and read(R/'training'/arm/'smoke/TERMINAL.json').get('status')!='COMPLETE':
    terminal=once(R/'training'/arm/'train/TERMINAL.json',dict(status='SKIPPED',utc=now(),error='Own smoke failed; no full train'))
   else:terminal=stage(arm,phase,locks)
   if terminal['status']=='RUNNING' or terminal['status'].startswith('WAIT_'):return 'TRAINING_'+arm+'_'+phase,locks
   emit(arm+'_'+phase+'_terminal',f'{arm} {phase}: {terminal["status"]}. '+str(R/'training'/arm/phase/'TERMINAL.json'),terminal['status'],42 if arm=='C' else 43)
 return 'TRAINING_STAGES_TERMINAL',locks

def main():
 if read(HERE/'CANCEL_NEW_JOBS.json').get('new_gpu_work_allowed') is False:return
 R.mkdir(parents=True,exist_ok=True)
 with (R/'coordinator.lock').open('a') as f:
  fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB);start=once(R/'START.json',dict(utc=now(),epoch=time.time(),deadline_epoch=time.time()+14*86400));state=read(R/'state.json');locks=[]
  try:
   while time.time()<start['deadline_epoch']:
    try:phase,locks=once_cycle(state,locks);state.update(phase=phase,utc=now(),pid=os.getpid());atomic(R/'state.json',state)
    except Exception:state.update(phase='RECOVERABLE_COORDINATOR_ERROR',error=traceback.format_exc(),utc=now(),pid=os.getpid());atomic(R/'state.json',state)
    if state['phase']=='COMPLETE':return 0
    time.sleep(20)
   emit('deadline','Finite14day coordinator deadline reached; no new jobs started, active jobs not killed.','TIMEOUT');return 5
  finally:
   for g in locks:g.close()
if __name__=='__main__':raise SystemExit(main())
