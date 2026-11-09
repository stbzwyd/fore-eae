"""Finite A100 held8 pipeline: original expert -> calibration/CF labels -> B0/P/bn E0.
No model-based scene selection, no training data writes, no process preemption.
"""
import argparse,datetime,fcntl,json,os,signal,socket,subprocess,sys,time,hashlib
from pathlib import Path
H=Path(__file__).resolve().parent;E=H.parents[1];S=E/'validation/scaleup_20261104'
COHORT=os.environ.get('FORE_E0_COHORT','held8')
W=E/'validation'/dict(held8='unseen_e0_20261106',added8='added8_e0_20261106',variant6='variant6_20261106')[COHORT]
sys.path[:0]=[str(E/'eval/gpu_pool_20261104'),str(E/'eval')]
import common as c
import admission
import coverage_drain_20261109 as coverage_drain
HOST=c.host_key();SIM=E.parents[2]/'benchmarks/envs/robotwin-sim/bin/python';PY=Path('/data/yandong.wang/workspace/shared/envs/openpi-fore-v2/bin/python')
RETRIES=3
ENV_ERRORS=('modulenotfounderror','importerror','connection reset','connection refused','broken pipe','no space left','input/output error','cuda error','cuda_error','out of memory','resource_exhausted','driver/library','failed to initialize nvml')
def read(p):return c.read(p)
def put(p,v):return c.atomic(p,v)
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def selected_tasks():
 p=read(S/'EVAL_PLAN.json')
 return p['cf_unseen_tasks8'] if COHORT=='held8' else p['cf_train_tasks16'][8:] if COHORT=='added8' else p['variant_tasks6']
def alive(d):
 if c.alive(read(d/'STARTED.json').get('owner',{})):return True
 t=read(d/'TRAINER_PID.json')
 try:return Path('/proc',str(t['pid']),'cmdline').read_bytes().decode().split('\0')[:-1]==t['argv']
 except (OSError,KeyError):return False

def static_jobs():
 plan=read(S/'EVAL_PLAN.json');jobs=[]
 for i,t in enumerate(selected_tasks()):
  root=W/'scenes'/t
  jobs.append(dict(name='scene_'+t,kind='scene',task=t,scene_root=str(root),priority=[0,i],sim=True,command=[str(SIM),'-B','-u',str(H/'worker.py'),'scene','--task',t,'--scene-root',str(root)]))
 return jobs

def prepare_task(t):
 root=W/'scenes'/t
 if (root/'IMPORTING.json').exists():return []
 if not read(root/'runtime'/t/'COMPLETE.json').get('complete'):return []
 if not (root/'MANIFEST.json').exists():
  r=subprocess.run([str(SIM),'-B',str(S/'generate_eval_scenes.py'),'freeze','--root',str(root),'--tasks',t],capture_output=True,text=True)
  if r.returncode:raise RuntimeError('Freeze '+t+': '+r.stderr[-1500:]+r.stdout[-1000:])
 if COHORT=='variant6':return prepare_variant(t,root)
 ck=E/'checkpoints/pi05_aloha_full_base';b0=E.parent/'20261019_pi05_control_confirmation/checkpoints/pi05_aloha_full_base/robotwin2_clean50x50_seed42_50k/30000'
 models={'B0':dict(checkpoint=str(b0),service='plain',variant='base'),'P':dict(checkpoint=str(ck/'sep2x2_20261105_plain_s42/4000'),service='scale',interface='raw_prefix',variant='check'),'bn42':dict(checkpoint=str(ck/'craft_20261101_obj14_fmonly_s42/4000'),service='craft',variant='check')}
 for name,exp,interface in [('expanded_plain','scaleup_20261104_plain_s42','raw_prefix'),('expanded_bn','scaleup_20261104_bottleneck_s42','bottleneck')]:
  cp=ck/exp/'9000'
  if (cp/'_CHECKPOINT_METADATA').is_file() and (cp/'params/_METADATA').is_file():
   models[name]=dict(checkpoint=str(cp),service='scale',interface=interface,variant='check')
 binding=dict(root=str(root/'expert'),manifest=str(root/'expert/MANIFEST.json'),manifest_sha256=sha(root/'expert/MANIFEST.json'))
 out=[];plan=read(S/'EVAL_PLAN.json');ti=selected_tasks().index(t)
 for mi,(name,m) in enumerate([('b0_calibration',models['B0']),*models.items()]):
  for rep in ([0] if name=='b0_calibration' else [0,1]):
   label=f'unseen1106_{name}_{t}_r{rep}';dest=W/'results'/label
   job=dict(m,name=label,kind='e0',case=name,checkpoint=m['checkpoint'],tasks=[t],episodes=list(range(20)),replicate=rep,out=str(dest),scene_panel=str(root/'panels'),expert_panel=binding,scene_manifest=str(root/'MANIFEST.json'),scene_manifest_sha256=sha(root/'MANIFEST.json'),batch_id='unseen8_20261106_frozen_a100',machine='a100_cluster',port_base=22000+ti*1000+mi*100+rep*20)
   if name=='b0_calibration':job['conditions']=['step']
   p=W/'descriptors'/(label+'.json')
   if not p.exists():put(p,job)
   out.append(dict(name=label,kind='e0',task=t,summary=str(dest/'summary.json'),job=str(p),priority=[2 if name=='b0_calibration' else 3,ti,rep,mi],sim=False,command=[str(PY),'-B','-u',str(H/'worker.py'),'e0','--job',str(p),'--gpu','{gpu}']))
 out.append(dict(name='feasibility_'+t,kind='feasibility',task=t,priority=[1,ti],sim=True,command=[str(SIM),'-B','-u',str(H/'worker.py'),'feasibility','--task',t,'--scene-root',str(root),'--output',str(W/'feasibility'/t)]))
 return out

def prepare_variant(t,root):
 ck=E/'checkpoints/pi05_aloha_full_base'
 models={'ctrl42':dict(checkpoint=str(ck/'s3B_ctrl_5k_g8/5000'),service='plain'),
         'P':dict(checkpoint=str(ck/'sep2x2_20261105_plain_s42/4000'),service='scale',interface='raw_prefix'),
         'bn42':dict(checkpoint=str(ck/'craft_20261101_obj14_fmonly_s42/4000'),service='craft')}
 old=read(E/'eval/variant_expand_20261031/craft_manifest_r4.json')
 manifest={k:old[k] for k in ['execute','denoise_steps','horizon','replicate','excluded_tasks','expert_interpretation','primary_budget','success','goal_definition']}
 manifest.update(protocol='variant6_20261106_frozen',batch_id='variant6_20261106_a100',machine='a100_cluster',
     cases=read(root/'VARIANT_CASES.json')['cases'],models=models,
     source_worker_sha256=sha(E/'eval/variant_expand_20261031/craft_worker_r4.py'),
     scene_manifest=str(root/'MANIFEST.json'),scene_manifest_sha256=sha(root/'MANIFEST.json'),cases_per_model=40)
 path=W/'descriptors'/(t+'.json')
 if not path.exists():put(path,manifest)
 out=[]
 for mi,name in enumerate(['expert',*models]):
  dest=W/'results'/t/name;phase='expert' if name=='expert' else 'policy'
  out.append(dict(name='variant_'+t+'_'+name,kind='variant',task=t,sim=False,priority=[1 if name=='expert' else 2,selected_tasks().index(t),mi],
      summary=str(dest/'validation/craft_variant_r4_20261101'/name/'summary.json'),
      command=[str(PY),'-B','-u',str(S/'run_variant_job.py'),'--manifest',str(path),'--output-root',str(dest),'--phase',phase,'--model',name,'--gpu','{gpu}','--port',str(38000+selected_tasks().index(t)*500+mi*80)]))
 return out

def refreshed(j):
 base=W/'jobs'/j['name'];term=read(base/'TERMINAL.json')
 if term:return term
 if j['kind']=='scene' and read(base/'EXTERNAL_ASSIGNMENT.json').get('status')=='ASSIGNED_H20':
  return dict(status='WAIT_EXTERNAL_SCENES',host='h20_pool',task=j['task'])
 for attempt in range(RETRIES+1):
  d=base/('attempt'+str(attempt));ex=read(d/'EXIT.json');started=read(d/'STARTED.json')
  if ex:
   okay=ex.get('returncode')==0
   if okay and j.get('summary'):okay=read(Path(j['summary'])).get('complete',False)
   if okay:
    term=dict(status='COMPLETE',utc=c.utc(),host=started.get('host'),attempt=attempt,summary=read(Path(j['summary'])) if j.get('summary') else None);put(base/'TERMINAL.json',term);return term
   texts='\n'.join(p.read_text(errors='replace')[-15000:] for p in [d/'native.log',d/'command.log'] if p.exists()).lower()
   environment=ex.get('returncode') in (None,-9,-11,-15,137) or any(x in texts for x in ENV_ERRORS)
   if attempt<RETRIES and environment:continue
   term=dict(status='FAILED',utc=c.utc(),host=started.get('host'),attempt=attempt,exit=ex,environment_failure=environment);put(base/'TERMINAL.json',term);return term
  if started:
   if started.get('host')==HOST and not alive(d):put(d/'EXIT.json',dict(returncode=None,reason='Owned runner and trainer disappeared',utc=c.utc()))
   return dict(status='RUNNING',host=started.get('host'),gpu=started.get('gpu'),owner=started.get('owner'),summary=read(Path(j['summary'])) if j.get('summary') else None)
  return dict(status='PENDING',attempt=attempt)

def locks(gpu):
 handles=[]
 try:
  paths=[E/'validation/gpu_pool_20261104/host_gpu_locks'/socket.gethostname()/f'gpu{gpu}.lock']
  if HOST=='a100-3':paths += [E/'validation/recovery_20261026'/f'gpu{gpu}.lock',E/'validation'/f'gpu{gpu}.lock']
  else:paths += [E/'validation/a100_pool_20261104/locks'/socket.gethostname()/f'gpu{gpu}.lock']
  for p in paths:p.parent.mkdir(exist_ok=True,parents=True);f=p.open('a');handles.append(f);fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
  if gpu not in c.gpu_snapshot()['idle_gpu_indices']:raise BlockingIOError()
  return handles
 except BlockingIOError:
  for f in handles:f.close()
  return None

def launch(j,state,gpu):
 if not coverage_drain.allow_new('unseen_'+COHORT,HOST,j):return False
 base=W/'jobs'/j['name'];base.mkdir(exist_ok=True,parents=True)
 try:claim=(base/'job.lock').open('a');fcntl.flock(claim,fcntl.LOCK_EX|fcntl.LOCK_NB)
 except BlockingIOError:return False
 hs=[]
 try:
  if refreshed(j)['status']!='PENDING':return False
  hs=locks(gpu) or []
  if not hs:return False
  if not coverage_drain.allow_new('unseen_'+COHORT,HOST,j):return False
  d=base/('attempt'+str(state['attempt']));d.mkdir(exist_ok=True)
  import eae_launch
  env=eae_launch.clean_environment();env.pop('CUDA_VISIBLE_DEVICES',None)
  if j['sim']:env=eae_launch.sim_environment(env,gpu)
  inherited=[*hs,claim]
  env.update(OMP_NUM_THREADS='6',OPENBLAS_NUM_THREADS='1',PYTHONDONTWRITEBYTECODE='1',SCALE_EVAL_LOCK_FDS=','.join(str(f.fileno()) for f in inherited),CRAFT_LOCK_FDS=','.join(str(f.fileno()) for f in inherited))
  cmd=[x.replace('{gpu}',str(gpu)) for x in j['command']]
  runner=['/usr/bin/python3','-B',str(E/'training/scaleup_20261104/train_runner.py'),'--directory',str(d),'--',*cmd]
  with (d/'native.log').open('a') as log:p=subprocess.Popen(runner,env=env,cwd=E,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,pass_fds=tuple(f.fileno() for f in inherited),start_new_session=True)
  put(d/'STARTED.json',dict(owner=c.identity(p.pid),host=HOST,gpu=gpu,command=cmd,utc=c.utc()))
  return True
 finally:
  for f in hs:f.close()
  claim.close()

def run():
 if HOST not in ['a100-1','a100-2','a100-3']:raise ValueError('This evaluation table is A100 only')
 N=W/'nodes'/HOST;N.mkdir(exist_ok=True,parents=True)
 with (N/'queue.lock').open('a') as guard:
  fcntl.flock(guard,fcntl.LOCK_EX|fcntl.LOCK_NB)
  while True:
   tasks=selected_tasks();jobs=static_jobs();errors={}
   for task in tasks:
    try:jobs+=prepare_task(task)
    except Exception as ex:errors[task]=repr(ex)
   states={j['name']:refreshed(j) for j in jobs}
   paused=not coverage_drain.allow_new('unseen_'+COHORT,HOST)
   free=c.gpu_snapshot()['idle_gpu_indices'] if admission.allow_new_work() and not paused else []
   if COHORT!='held8':
    primary=read(E/'validation/unseen_e0_20261106/nodes'/HOST/'CURRENT.json')
    if any(v.get('status')=='PENDING' for v in primary.get('jobs',{}).values()):free=[]
   # Reserve only an unassigned arm or this host's still-active training arm.
   # A plain arm already bound to H20 must not idle every free A100 forever.
   training=E/'training/scaleup_20261104'
   if len(free)==8 and read(training/'MULTIHOST_RELEASE.json').get('status')=='RELEASED':
    assignments={a:read(training/'multihost_runtime'/(a+'_HOST.json')) for a in ['fm','bottleneck']}
    phases=read(training/'multihost_runtime/CURRENT.json').get('arms',{})
    if any(not v or (v.get('host')==HOST and phases.get(a,{}).get('phase') not in ['ARM_COMPLETE','FAILED','NEEDS_ATTENTION']) for a,v in assignments.items()):free=[]
   for j in sorted(jobs,key=lambda j:j['priority']):
    state=states[j['name']]
    if not free:break
    if state['status']=='PENDING' and launch(j,state,free[0]):free.pop(0)
   put(N/'CURRENT.json',dict(utc=c.utc(),host=HOST,cohort=COHORT,phase='RUNNING_OR_WAITING',owner=c.identity(os.getpid()),jobs=states,new_dispatch_paused=paused,dispatch_policy=str(coverage_drain.POLICY),task_preparation_errors=errors,scene_target=len(tasks)*20,models=['ctrl42','P','bn42'] if COHORT=='variant6' else ['B0','P','bn42'],noise_replicates=[0,1]))
   target=30 if COHORT=='variant6' else 72
   if len(jobs)>=target and all(s['status'] in ['COMPLETE','FAILED'] for s in states.values()):
    put(N/'BASE_MODELS_COMPLETE.json',dict(utc=c.utc(),states=states,waiting_for_expanded_models=True))
    next_cohort={'held8':'added8','added8':'variant6'}.get(COHORT)
    if next_cohort and not (N/'NEXT_COHORT_STARTED.json').exists():
     env=dict(os.environ,FORE_E0_COHORT=next_cohort)
     with (N/'next_cohort.log').open('ab') as log:
      child=subprocess.Popen(['/usr/bin/python3','-B','-u',str(H/'controller.py'),'--supervise'],env=env,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
      observer=None
      if HOST=='a100-3' and next_cohort!='variant6':
       observer=subprocess.Popen([str(SIM),'-B','-u',str(H/'report.py')],env=env,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
     put(N/'NEXT_COHORT_STARTED.json',dict(utc=c.utc(),cohort=next_cohort,pid=child.pid,report_pid=observer.pid if observer else None))
    if COHORT=='variant6':put(N/'FINISHED.json',dict(utc=c.utc(),states=states));return
    if len(jobs)==104:put(N/'FINISHED.json',dict(utc=c.utc(),states=states));return
   time.sleep(15)
def supervise():
 N=W/'nodes'/HOST;N.mkdir(exist_ok=True,parents=True)
 with (N/'supervisor.lock').open('a') as guard:
  fcntl.flock(guard,fcntl.LOCK_EX|fcntl.LOCK_NB)
  for retry in range(4):
   with (N/f'controller_{time.time_ns()}.log').open('x') as log:p=subprocess.Popen(['/usr/bin/python3','-B','-u',str(H/'controller.py'),'--run'],stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
   while p.poll() is None:
    put(N/'WATCH.json',dict(utc=c.utc(),pid=p.pid,restarts=retry));time.sleep(20)
   if p.returncode==0:return
  put(N/'FAILED.json',dict(utc=c.utc(),reason='Controller3 recovery attempts exhausted; workers retained'))
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--run',action='store_true');p.add_argument('--supervise',action='store_true');a=p.parse_args();supervise() if a.supervise else run()
