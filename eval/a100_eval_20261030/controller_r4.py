"""Finite same-machine evaluation batch; native EAE does the simulation and policy work."""
import argparse,datetime,fcntl,hashlib,json,os,socket,subprocess,sys,time,uuid
from pathlib import Path
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[1];WORK=HERE/'runtime';RUNNER=HERE/'runner_r3.py';BATCH='a100_round2_20261030_v1';HOST='deepx-a100-40g-3'
sys.path.insert(0,str(ROOT/'eval/gpu_pool_20261104'))
import admission
def now():return datetime.datetime.now(datetime.timezone.utc).isoformat()
def read(p,default=None):
 try:return json.loads(Path(p).read_text())
 except FileNotFoundError:return {} if default is None else default
def atomic(p,v):
 p=Path(p);p.parent.mkdir(exist_ok=True,parents=True);q=p.with_name(p.name+'.'+uuid.uuid4().hex+'.tmp');q.write_text(json.dumps(v,indent=2)+'\n');os.replace(q,p)
def ident(pid):
 try:
  p=Path('/proc')/str(pid);s=(p/'stat').read_text().rsplit(')',1)[1].split();argv=[x.decode() for x in (p/'cmdline').read_bytes().split(b'\0') if x];return dict(pid=pid,ticks=int(s[19]),uid=p.stat().st_uid,argv=argv,state=s[0],script=next((str(HERE/n) for n in ('runner_r3.py','runner_r2.py','runner.py','launch_r3.py','launch_r2.py') if str(HERE/n) in argv),None))
 except OSError:return None
def same(v):
 w=ident(v['pid']) if v else None
 return w is not None and w['state']!='Z' and all(w[k]==v[k] for k in ['ticks','uid']) and (v['script'] in w['argv'] if v.get('script') else w['argv']==v['argv'])
def collect(registry,job,status,folder):
 payload=dict(registry=str(registry),name=job['name'],status=status,attempt_dir=str(folder));key=hashlib.sha256(json.dumps(payload,sort_keys=True).encode()).hexdigest();p=WORK/'report_tasks'/(key+'.json')
 if not p.exists():atomic(p,payload)
def check(job,smoke=False):
 out=Path(job['out']);summary=read(out/'summary.json');status=read(out/'status.json');expected=len(job['tasks'])*len(job['episodes'])
 if summary.get('complete') is not True or summary.get('episodes')!=expected or status.get('failed'):raise ValueError('Missing/incomplete native result or technical worker failure')
 if smoke and any(status.get('retries',{}).values()):raise ValueError('Smoke had a technical worker retry')
 for task in job['tasks']:
  for episode in job['episodes']:
   p=out/task/f'episode{episode:03d}'/'result.json';v=read(p)
   if not v.get('complete') or (smoke and v.get('skipped')):raise ValueError('Missing/incomplete/skipped native scene: '+str(p))
 return summary
def panels(job):
 if job['kind']=='e0':return job
 ready=read(HERE/'PANEL_READY_REFERENCE.json');p=Path(ready['ready_path']);v=read(p)
 if v.get('status')!='PASS':return None
 for name,h in v['source_sha256'].items():
  if hashlib.sha256(Path(name).read_bytes()).hexdigest()!=h:raise ValueError('Frozen new panel source changed: '+name)
 panel=v['panels'][job['panel']];actual=dict(job,episodes=panel['episodes'],scene_panel=panel['scene_panel'],panel_ready_path=str(p),panel_ready_sha256=hashlib.sha256(p.read_bytes()).hexdigest())
 if len(actual['episodes'])!=job['panel_episode_count']:raise ValueError('Frozen panel size differs')
 return actual
def gpus():
 raw=subprocess.check_output(['nvidia-smi','--query-gpu=index,uuid,memory.used','--format=csv,noheader,nounits'],text=True,timeout=20);rows={int(x.split(',')[0]):[s.strip() for s in x.split(',')] for x in raw.splitlines()};apps=subprocess.check_output(['nvidia-smi','--query-compute-apps=pid,gpu_uuid','--format=csv,noheader,nounits'],text=True,timeout=20);active={x.split(',')[-1].strip() for x in apps.splitlines() if x.strip()};free=[]
 if not admission.allow_new_work():return [],rows
 for i in range(7):
  if rows[i][1] in active or int(rows[i][2])>256:continue
  with (ROOT/'validation/recovery_20261026'/('gpu'+str(i)+'.lock')).open('a') as f:
   try:fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB);free.append(i)
   except BlockingIOError:pass
 return free,rows
def priority(job):
 if 'schedule_group' in job:return (job['schedule_group'],job.get('schedule_order',0),0,job['replicate'])
 group=0 if job['case'] in ['press43','fm43'] else 2 if job['case']=='fm43cfg15' else 1
 if job['panel']=='main_rest':group=100
 model={'fm42':0,'fm43':0,'press43':1,'cfgplain':1,'cfg15':2,'bridgepos':3}.get(job['case'],0)
 return group,{'e0':0,'original':1,'screen2':2,'main_rest':3}.get(job['kind'],{'original':1,'screen2':2,'main_rest':3}.get(job['panel'],9)),model,job['replicate']
_LIVE_CACHE=None
def live_attempt(folder):
 global _LIVE_CACHE
 if _LIVE_CACHE is None:
  _LIVE_CACHE=[]
  for p in Path('/proc').glob('[0-9]*'):
   try:
    v=ident(int(p.name))
    if v and v['uid']==os.getuid() and v['state']!='Z':_LIVE_CACHE.append(v)
   except (OSError,ValueError):pass
 expected=[str(folder/'job.json'),str(folder)]
 for v in _LIVE_CACHE:
  try:
   args=v['argv']
   if str(folder/'job.json') in args and (str(HERE/'runner.py') in args or str(HERE/'runner_r2.py') in args or str(RUNNER) in args):
    v['script']=next(str(HERE/n) for n in ('runner_r3.py','runner_r2.py','runner.py') if str(HERE/n) in args);return v
   if str(folder/'job.json') in args and any(str(HERE/n) in args for n in ('launch_r3.py','launch_r2.py')):
    v['script']=next(str(HERE/n) for n in ('launch_r3.py','launch_r2.py') if str(HERE/n) in args);v['native_without_runner']=True;return v
  except (OSError,ValueError):pass
 return None

_VALIDATED={}
def validated_complete(actual,ex):
 if ex.get('returncode')!=0:return None
 key=(actual['out'],ex.get('finished_epoch'))
 if key in _VALIDATED:return _VALIDATED[key]
 try:value=check(actual)
 except ValueError:return None
 _VALIDATED[key]=value
 return value
def attempt_order(folder):
 return int(folder.name.removeprefix('attempt'))
def reconcile_attempts(state,formal):
 """Correct the old wrapper's false exit reports using durable native evidence.

 The earliest valid attempt is always primary; score never enters selection.
 Extra retries stay visible and may finish, but cannot replace the primary.
 """
 global _LIVE_CACHE
 _LIVE_CACHE=None
 for registered in formal:
  base=WORK/'attempts'/registered['name']
  candidates=[]
  for d in sorted(base.glob('attempt*'),key=attempt_order):
   if not (d/'job.json').is_file():continue
   actual=read(d/'job.json');ex=read(d/'EXIT.json');live=live_attempt(d);summary=None
   summary=validated_complete(actual,ex)
   if summary is not None or live:
    candidates.append((d,actual,summary,live))
  if not candidates:continue
  d,actual,summary,live=candidates[0]
  prior=state['jobs'].get(registered['name'],{})
  gpu=None
  if live:
   a=live['argv']
   for flag in ('--gpu','--gpus'):
    if flag in a:
     try:gpu=int(a[a.index(flag)+1])
     except (ValueError,IndexError):pass
  corrected=dict(status='COMPLETE' if summary is not None else 'RUNNING',attempt=attempt_order(d),
    attempt_dir=str(d),runner=live,gpu=gpu,actual_name=actual['name'],
    primary_attempt_policy='earliest valid native attempt, independent of score',
    extra_attempts=[str(x[0]) for x in candidates[1:]],
    adopted_native_without_runner=bool(live and live.get('native_without_runner')))
  if summary is not None:corrected.update(summary=summary,finished_utc=now())
  else:corrected['started_utc']=prior.get('started_utc',now())
  signature=(prior.get('status'),prior.get('attempt_dir'),prior.get('actual_name'))
  target=(corrected['status'],corrected['attempt_dir'],corrected['actual_name'])
  if signature!=target:
   stamp=str(time.time_ns());receipt=WORK/'reconciliation_r3'/('correction_'+stamp+'.json')
   atomic(receipt,dict(utc=now(),job=registered['name'],previous=prior,reconciled=corrected,
                      reason='old runner_r2 exec argv race; native outputs preserved'))
   corrected['reconciliation_receipt']=str(receipt)
  else:
   for k in ('started_utc','finished_utc','reconciliation_receipt'):
    if k in prior:corrected[k]=prior[k]
  state['jobs'][registered['name']]=corrected
  collect(d/'registry.json',actual,'COMPLETE' if summary is not None else 'RUNNING',d)
  for extra_d,extra_actual,extra_summary,extra_live in candidates[1:]:
   collect(extra_d/'registry.json',extra_actual,'DUPLICATE_COMPLETE' if extra_summary is not None else 'DUPLICATE_RUNNING',extra_d)

def queue_manifest():
 pointer=read(HERE/'QUEUE_REVISION_CURRENT.json')
 if not pointer:return read(HERE/'manifest.frozen.json')
 p=Path(pointer['registry'])
 if hashlib.sha256(p.read_bytes()).hexdigest()!=pointer['sha256']:raise ValueError('Queue revision SHA mismatch')
 return read(p)
def scheduler_policy():return read(HERE/'SCHEDULER_POLICY_20261031.json',{})
def new_attempt_blocked(job,policy=None):
 policy=scheduler_policy() if policy is None else policy
 return bool(policy.get('retired_old_line')) or job.get('service') in policy.get('blocked_new_services',[])
def drain_readback(state):
 policy=scheduler_policy()
 if not policy.get('training_drain',{}).get('enabled'):return False
 raw=subprocess.check_output(['nvidia-smi','--query-gpu=index,uuid,memory.used','--format=csv,noheader,nounits'],text=True,timeout=20)
 apps=subprocess.check_output(['nvidia-smi','--query-compute-apps=pid,gpu_uuid','--format=csv,noheader,nounits'],text=True,timeout=20)
 rows=[[x.strip() for x in line.split(',')] for line in raw.splitlines()];locks=[];free=[]
 try:
  for i in range(8):
   f=(ROOT/'validation/recovery_20261026'/('gpu'+str(i)+'.lock')).open('a')
   try:fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB);locks.append(f);free.append(i)
   except BlockingIOError:f.close()
  ready=not apps.strip() and len(free)==8 and all(int(row[2])<=256 for row in rows)
  atomic(WORK/'TRAINING_DRAIN.json',dict(utc=now(),status='READY_FOR_EXPLICIT_TRAIN_LAUNCH' if ready else 'DRAINING_NO_NEW_EVAL',free_locks=free,gpu_rows=rows,compute_apps=apps,training_started=False,policy=policy))
 finally:
  for f in locks:f.close()
 state['training_drain_active']=True
 return True
def run():
 if socket.gethostname()!=HOST:raise ValueError('A100-3 only')
 WORK.mkdir(exist_ok=True)
 with (WORK/'controller.lock').open('a') as guard:
  fcntl.flock(guard,fcntl.LOCK_EX|fcntl.LOCK_NB);manifest=read(HERE/'manifest.json');state=read(WORK/'state.json',dict(jobs={},smoke_peak_MiB={}))
  while True:
   state.update(pid=os.getpid(),heartbeat_utc=now(),batch_id=BATCH,machine='a100-3');free,rows=gpus()
   for i in range(7):state.setdefault('gpu_dynamic_peak_MiB',{})[str(i)]=max(state.get('gpu_dynamic_peak_MiB',{}).get(str(i),0),int(rows[i][2]))
   if not state.get('smoke_accepted'):
    for i in [0,1]:state['smoke_peak_MiB'][str(i)]=max(state['smoke_peak_MiB'].get(str(i),0),int(rows[i][2]))
   if not state.get('smoke_accepted'):
    state['phase']='SMOKE_RUNNING';all_done=True
    for job in [j for j in manifest['jobs'] if j.get('smoke')]:
     r=read(Path(job['out'])/'BATCH_LAUNCH.json');alive=ident(r.get('pid',0))
     if alive and alive['ticks']==r.get('start_ticks') and alive['state']!='Z':all_done=False;continue
     try:check(job,True)
     except ValueError as e:state.update(phase='SMOKE_TECHNICAL_FAILURE',error=str(e));atomic(WORK/'state.json',state);return 4
    if not all_done:atomic(WORK/'state.json',state);time.sleep(15);continue
    state['smoke_accepted']=True;peak=max(state['smoke_peak_MiB'].values());state['sims_per_gpu']=2 if peak<30000 else 1;state['fixed_resources']=dict(gpus_per_job=1,sims_per_gpu=state['sims_per_gpu'],OMP_NUM_THREADS=8);atomic(HERE/'SMOKE_ACCEPTANCE.json',dict(status='PASS',utc=now(),technical_errors=0,smoke_peak_MiB=state['smoke_peak_MiB'],formal_fixed_resources=state['fixed_resources'],policy_success_not_required=True));atomic(HERE/'manifest.frozen.json',manifest)
    for job in [j for j in manifest['jobs'] if j.get('smoke')]:collect(HERE/'manifest.frozen.json',job,'COMPLETE',Path(job['out']))
   manifest=queue_manifest();formal=sorted([j for j in manifest['jobs'] if not j.get('smoke') and not j.get('queue_disabled')],key=priority)
   reconcile_attempts(state,formal)
   for smoke_job in [j for j in manifest['jobs'] if j.get('smoke')]:collect(HERE/'manifest.frozen.json',smoke_job,'COMPLETE',Path(smoke_job['out']))
   for job in formal:
    rec=state['jobs'].get(job['name'],{})
    if rec.get('status')!='RUNNING':continue
    if same(rec['runner']):continue
    d=Path(rec['attempt_dir']);actual=read(d/'job.json');ex=read(d/'EXIT.json');error=None
    try:
     if ex.get('returncode')!=0 and not rec.get('adopted_native_without_runner'):raise ValueError('Native launch exit is nonzero/missing: '+str(ex))
     summary=check(actual);rec.update(status='COMPLETE',finished_utc=now(),summary=summary,actual_name=actual['name'])
    except ValueError as e:error=str(e);rec.update(status='FAILED' if rec.get('attempt',0)>=2 else 'RETRY_PENDING',error=error,finished_utc=now())
    collect(d/'registry.json',actual,'TECHNICAL_FAILURE' if error else 'COMPLETE',d);atomic(d/'TERMINAL_R3.json',rec)
   free,_=gpus();state['admission']=admission.decision();draining=drain_readback(state);e0_waiting=any(j['kind']=='e0' and state['jobs'].get(j['name'],{}).get('status') not in ['COMPLETE','FAILED'] for j in formal)
   for job in formal:
    if not free or draining or not admission.allow_new_work():break
    rec=state['jobs'].get(job['name'],{})
    if rec.get('status') in ['RUNNING','COMPLETE','FAILED']:continue
    if new_attempt_blocked(job):
     state.setdefault('waiting_errors',{})[job['name']]='NEW_ATTEMPTS_BLOCKED_BY_SERVICE_POLICY';continue
    hold=read(HERE/'TECHNICAL_HOLD_E0_20261031.json')
    if job['kind']=='e0' and hold.get('active') and not job.get('expert_panel'):
     state.setdefault('waiting_errors',{})[job['name']]='TECHNICAL_HOLD_E0_EXPERT_PAIRING';continue
    if job['panel']=='main_rest' and scheduler_policy().get('defer_main_rest',True):
     state.setdefault('waiting_errors',{})[job['name']]='DEFERRED_UNTIL_FOUR_TWEAKS_AND_CD_COMPLETE';continue
    try:actual=panels(job)
    except Exception as e:state.setdefault('waiting_errors',{})[job['name']]=str(e);continue
    if actual is None:state.setdefault('waiting_errors',{})[job['name']]='WAIT_MANIFEST';continue
    attempt=rec.get('attempt',-1)+1;actual=dict(actual)
    if attempt:actual.update(name=job['name']+'_retry'+str(attempt),out=str(ROOT/'eval/results'/(job['name']+'_retry'+str(attempt))))
    d=WORK/'attempts'/job['name']/('attempt'+str(attempt));d.parent.mkdir(parents=True,exist_ok=True)
    if d.exists():
     alive=live_attempt(d)
     if alive or (d/'EXIT.json').exists():
      state['jobs'][job['name']]=dict(status='RUNNING',attempt=attempt,attempt_dir=str(d),runner=alive,adopted_native_without_runner=bool(alive and alive.get('native_without_runner')),gpu=None,actual_name=read(d/'job.json').get('name',actual['name']),reconciled_utc=now());atomic(WORK/'state.json',state);continue
     interrupted=dict(status='CRASH_INTERRUPTED',error='Attempt directory exists without live exact runner/launcher or durable exit',utc=now(),attempt=attempt)
     if not (d/'CRASH_INTERRUPTED.json').exists():atomic(d/'CRASH_INTERRUPTED.json',interrupted)
     crashjob=read(d/'job.json') or actual;crashregistry=d/'CRASH_REGISTRY.json'
     if not crashregistry.exists():atomic(crashregistry,dict(batch_id=BATCH,machine='a100-3',jobs=[crashjob]))
     collect(crashregistry,crashjob,'TECHNICAL_FAILURE',d)
     state['jobs'][job['name']]=dict(status='FAILED' if attempt>=2 else 'RETRY_PENDING',attempt=attempt,error=interrupted['error'],attempt_dir=str(d));atomic(WORK/'state.json',state);continue
    d.mkdir(exist_ok=False);atomic(d/'job.json',actual);atomic(d/'registry.json',dict(batch_id=actual['batch_id'],machine=actual['machine'],jobs=[actual]));gpu=free.pop(0);cmd=['setsid','nohup','/usr/bin/python3','-B','-u',str(RUNNER),'--attempt-dir',str(d),'--job',str(d/'job.json'),'--gpu',str(gpu),'--sims',str(state['sims_per_gpu'])]
    with (d/'runner.log').open('x') as out:p=subprocess.Popen(cmd,cwd=ROOT,env=dict(os.environ,OMP_NUM_THREADS='8'),stdin=subprocess.DEVNULL,stdout=out,stderr=subprocess.STDOUT)
    state['jobs'][job['name']]=dict(status='RUNNING',attempt=attempt,attempt_dir=str(d),runner=dict(ident(p.pid),script=str(RUNNER)),gpu=gpu,started_utc=now(),actual_name=actual['name']);atomic(WORK/'state.json',state)
   complete=all(state['jobs'].get(j['name'],{}).get('status') in ['COMPLETE','FAILED'] for j in formal)
   state['phase']='COMPLETE_WITH_FAILURES' if complete and any(r['status']=='FAILED' for r in state['jobs'].values()) else 'COMPLETE' if complete else 'EVALUATING_OR_WAIT_MANIFEST';atomic(WORK/'state.json',state)
   if complete and any(live_attempt(d) for j in formal for d in (WORK/'attempts'/j['name']).glob('attempt*')):
    state['phase']='WAIT_EXISTING_DUPLICATE_COMPLETION';atomic(WORK/'state.json',state);time.sleep(15);continue
   if complete:return 0
   time.sleep(15)
def supervise():
 WORK.mkdir(exist_ok=True)
 with (WORK/'keeper_r2.lock').open('a') as f:
  fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB);child=None;restarts=0;reporter=None;report_restarts=0;deadline=time.monotonic()+72*3600
  while time.monotonic()<deadline:
   s=read(WORK/'state.json');done=s.get('phase') in ['COMPLETE','COMPLETE_WITH_FAILURES','SMOKE_TECHNICAL_FAILURE']
   if not done and (child is None or child.poll() is not None):
    if child:restarts+=1
    if restarts>3:atomic(WORK/'keeper_r2.json',dict(status='FAILED_RESTART_LIMIT',utc=now()));return 4
    with (WORK/('controller_r2_'+str(time.time_ns())+'.log')).open('x') as out:child=subprocess.Popen([sys.executable,'-B','-u',str(Path(__file__)),'--run'],cwd=ROOT,stdin=subprocess.DEVNULL,stdout=out,stderr=subprocess.STDOUT,start_new_session=True)
   if not (WORK/'reporting/COMPLETE.json').exists() and (reporter is None or reporter.poll() is not None):
    if reporter:report_restarts+=1
    if report_restarts<=3:
     with (WORK/('reporter_'+str(time.time_ns())+'.log')).open('x') as out:reporter=subprocess.Popen([sys.executable,'-B','-u',str(HERE/'reporter.py')],cwd=ROOT,env=dict(os.environ,CUDA_VISIBLE_DEVICES='',JAX_PLATFORMS='cpu'),stdin=subprocess.DEVNULL,stdout=out,stderr=subprocess.STDOUT,start_new_session=True)
   atomic(WORK/'keeper_r2.json',dict(status='RUNNING',pid=os.getpid(),controller=ident(child.pid) if child and child.poll() is None else None,reporter=ident(reporter.pid) if reporter and reporter.poll() is None else None,restarts=restarts,reporter_restarts=report_restarts,utc=now()))
   if done and (WORK/'reporting/COMPLETE.json').exists():return 0
   time.sleep(10)
  return 5
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--run',action='store_true');p.add_argument('--supervise',action='store_true');a=p.parse_args();raise SystemExit(supervise() if a.supervise else run())
