"""Finite H20-only CFG scan; leaves existing workloads and all raw results intact."""
import argparse,datetime,fcntl,hashlib,json,os,signal,socket,subprocess,sys,time,uuid
from pathlib import Path
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[1];WORK=HERE/'runtime';HOST='dsw-256313-7c5577578f-l44qk';RUNNER=HERE/'runner_r2.py'
def now():return datetime.datetime.now(datetime.timezone.utc).isoformat()
def read(p,default=None):
 try:return json.loads(Path(p).read_text())
 except FileNotFoundError:return {} if default is None else default
def atomic(p,v):
 p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);q=p.with_name(p.name+'.'+uuid.uuid4().hex+'.tmp');q.write_text(json.dumps(v,indent=2)+'\n');os.replace(q,p)
def identity(pid,script=None):
 try:
  p=Path('/proc')/str(pid);s=(p/'stat').read_text().rsplit(')',1)[1].split();a=[x.decode() for x in (p/'cmdline').read_bytes().split(b'\0') if x]
  return dict(pid=pid,ticks=int(s[19]),uid=p.stat().st_uid,argv=a,state=s[0],script=script)
 except OSError:return None
def same(v):
 w=identity(v['pid']) if v else None
 return bool(w and w['state']!='Z' and all(w[k]==v[k] for k in ('ticks','uid')) and (v['script'] in w['argv'] if v.get('script') else w['argv']==v['argv']))
def snapshot_processes():
 out=[]
 for p in Path('/proc').glob('[0-9]*'):
  v=identity(int(p.name))
  if v and v['uid']==os.getuid() and v['state']!='Z':out.append(v)
 return out
def live(folder,processes):
 for v in processes:
  if str(folder/'job.json') in v['argv']:
   for script in (RUNNER,HERE/'launch_h204_r2.py',HERE/'runner.py',HERE/'launch_h204.py'):
    if str(script) in v['argv']:return dict(v,script=str(script),native_without_runner=script!=RUNNER)
 return None
_VALIDATED={}
def checked(job):
 out=Path(job['out']);s=read(out/'summary.json');st=read(out/'status.json');n=len(job['tasks'])*len(job['episodes'])
 if not s.get('complete') or s.get('episodes')!=n or s.get('expected')!=n or st.get('failed'):raise ValueError('Native scene/summary incomplete or worker error')
 for task in job['tasks']:
  for ep in job['episodes']:
   r=read(out/task/f'episode{ep:03d}'/'result.json')
   if not r.get('complete') or r.get('skipped'):raise ValueError('Missing/unfinished/skipped native scene')
 if job['kind']=='e0':
  from e0_fixed_panel_contract_20261031 import validate_copied
  validate_copied(job['expert_panel'],out,job['tasks'],job['episodes'])
 return s
def report_task(folder,job,status):
 v=dict(registry=str(folder/'registry.json'),name=job['name'],status=status,attempt_dir=str(folder));key=hashlib.sha256(json.dumps(v,sort_keys=True).encode()).hexdigest();p=WORK/'report_tasks'/(key+'.json')
 if not p.exists():atomic(p,v)
def jobs_and_phase2():
 m=read(HERE/'REGISTRY.json');jobs=list(m['jobs']);p=read(HERE/'PHASE2_READY.json')
 if p.get('registry'):
  registry=Path(p['registry'])
  if hashlib.sha256(registry.read_bytes()).hexdigest()!=p['sha256']:raise ValueError('Phase2 registry SHA differs')
  extra=read(registry)
  if extra['batch_id']!=m['batch_id'] or extra['machine']!='h20-4':raise ValueError('Phase2 machine/batch differ')
  jobs+=extra['jobs']
 if len({j['name'] for j in jobs})!=len(jobs):raise ValueError('Duplicate CFG job name')
 return jobs,p

def resources(state):
 raw=subprocess.check_output(['nvidia-smi','--query-gpu=index,uuid,memory.used','--format=csv,noheader,nounits'],text=True,timeout=30);rows={int(x.split(',')[0]):[v.strip() for v in x.split(',')] for x in raw.splitlines()};apps=subprocess.check_output(['nvidia-smi','--query-compute-apps=pid,gpu_uuid','--format=csv,noheader,nounits'],text=True,timeout=30);busy={x.split(',')[-1].strip() for x in apps.splitlines() if x.strip()};free=[];since=state.setdefault('idle_since',{})
 for i in range(8):
  key=str(i);idle=rows[i][1] not in busy and int(rows[i][2])<=256
  if not idle:since.pop(key,None);continue
  since.setdefault(key,time.time());locks=[]
  try:
   for directory in [ROOT/'validation',ROOT/'validation/recovery_20261026']:
    directory.mkdir(exist_ok=True,parents=True);f=(directory/('gpu'+str(i)+'.lock')).open('a');locks.append(f);fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
   # Existing controllers get first opportunity to take newly free cards1–7.
   if i==0 or time.time()-since[key]>=90:free.append(i)
  except BlockingIOError:since.pop(key,None)
  finally:
   for f in locks:f.close()
 state['resources']=dict(utc=now(),rows=rows,compute_apps=apps,free_after_priority_grace=free)
 return free

def drop_gate():
 for name in read(HERE/'REGISTRY.json')['original_drop15_gate']:
  s=read(ROOT/'eval/results'/name/'summary.json')
  if not s.get('complete') or s.get('episodes')!=160:return False
 return True

def reconcile(state,jobs):
 processes=snapshot_processes()
 for canonical in jobs:
  valid=[]
  for folder in sorted((WORK/'attempts'/canonical['name']).glob('attempt*'),key=lambda p:int(p.name[7:])):
   if not (folder/'job.json').is_file():continue
   actual=read(folder/'job.json');exitv=read(folder/'EXIT.json');v=live(folder,processes);summary=None
   if exitv.get('returncode')==0:
    key=(str(folder),exitv.get('finished_epoch'))
    if key in _VALIDATED:summary=_VALIDATED[key]
    else:
     try:summary=checked(actual);_VALIDATED[key]=summary
     except ValueError:pass
   if v or summary is not None:valid.append((folder,actual,v,summary))
  if valid:
   folder,actual,v,summary=valid[0];old=state['jobs'].get(canonical['name'],{});rec=dict(status='COMPLETE' if summary is not None else 'RUNNING',attempt=int(folder.name[7:]),attempt_dir=str(folder),actual_name=actual['name'],runner=v,primary_attempt_policy='earliest_valid_no_score_selection',started_utc=old.get('started_utc',now()))
   if summary is not None:rec.update(summary=summary,finished_utc=old.get('finished_utc',now()));report_task(folder,actual,'COMPLETE')
   elif '--gpu' in v['argv']:rec['gpu']=int(v['argv'][v['argv'].index('--gpu')+1])
   if old.get('gpu') is not None:rec.setdefault('gpu',old['gpu'])
   state['jobs'][canonical['name']]=rec
 for canonical in jobs:
  rec=state['jobs'].get(canonical['name'],{})
  if rec.get('status')!='RUNNING' or same(rec.get('runner')):continue
  folder=Path(rec['attempt_dir']);actual=read(folder/'job.json');ex=read(folder/'EXIT.json')
  try:
   if ex.get('returncode')!=0:raise ValueError('Native exit missing/nonzero after both runner and launcher exited: '+str(ex))
   summary=checked(actual);rec.update(status='COMPLETE',summary=summary,finished_utc=now());status='COMPLETE'
  except ValueError as e:rec.update(status='FAILED' if rec['attempt']>=state.get('retry_limit_index',{}).get(canonical['name'],2) else 'RETRY_PENDING',error=str(e),finished_utc=now());status='TECHNICAL_FAILURE'
  p=folder/'TERMINAL.json'
  if not p.exists():atomic(p,rec)
  report_task(folder,actual,status)

def run():
 if socket.gethostname()!=HOST:raise ValueError('H20-4 only')
 WORK.mkdir(parents=True,exist_ok=True)
 with (WORK/'controller.lock').open('a') as guard:
  fcntl.flock(guard,fcntl.LOCK_EX|fcntl.LOCK_NB);state=read(WORK/'state.json',dict(jobs={}));deadline=time.monotonic()+72*3600
  while time.monotonic()<deadline:
   jobs,phase2=jobs_and_phase2();state.update(pid=os.getpid(),heartbeat_utc=now(),machine='h20-4',batch_id='h20_cfgscan_20261031_v1',registered_jobs=len(jobs));reconcile(state,jobs);free=resources(state)
   for job in sorted(jobs,key=lambda j:j.get('schedule_priority',[3,0,0,0])):
    if not free:break
    rec=state['jobs'].get(job['name'],{})
    if rec.get('status') in ('RUNNING','COMPLETE','FAILED'):continue
    if job.get('wait_original_drop15') and not drop_gate():state.setdefault('waiting',{})[job['name']]='WAIT_ORIGINAL_DROP15_E0_E1_COMPLETE';continue
    attempt=rec.get('attempt',-1)+1;folder=WORK/'attempts'/job['name']/('attempt'+str(attempt))
    if folder.exists():
     # A crash before a durable state update is preserved; exact live adoption
     # above prevents spawning another copy of a still-running native process.
     reason=dict(status='CRASH_INTERRUPTED',utc=now(),attempt=attempt,reason='No valid live process/native completion found for existing attempt directory')
     if not (folder/'CRASH_INTERRUPTED.json').exists():atomic(folder/'CRASH_INTERRUPTED.json',reason)
     state['jobs'][job['name']]=dict(status='FAILED' if attempt>=state.get('retry_limit_index',{}).get(job['name'],2) else 'RETRY_PENDING',attempt=attempt,attempt_dir=str(folder));continue
    folder.mkdir(parents=True);actual=dict(job)
    if attempt:actual.update(name=job['name']+'_retry'+str(attempt),out=str(ROOT/'eval/results'/(job['name']+'_retry'+str(attempt))))
    atomic(folder/'job.json',actual);atomic(folder/'registry.json',dict(batch_id=actual['batch_id'],machine=actual['machine'],jobs=[actual]));gpu=free.pop(0)
    cmd=['setsid','nohup','/usr/bin/python3','-B','-u',str(RUNNER),'--attempt-dir',str(folder),'--job',str(folder/'job.json'),'--gpu',str(gpu),'--sims','2']
    with (folder/'runner.log').open('x') as out:child=subprocess.Popen(cmd,cwd=ROOT,stdin=subprocess.DEVNULL,stdout=out,stderr=subprocess.STDOUT,env=dict(os.environ,OMP_NUM_THREADS='8'))
    state['jobs'][job['name']]=dict(status='RUNNING',attempt=attempt,attempt_dir=str(folder),actual_name=actual['name'],runner=identity(child.pid,str(RUNNER)),gpu=gpu,started_utc=now());atomic(WORK/'state.json',state)
   complete=all(state['jobs'].get(j['name'],{}).get('status') in ('COMPLETE','FAILED') for j in jobs)
   final=phase2.get('selection_complete') is True
   state['phase']='COMPLETE_WITH_FAILURES' if complete and final and any(v['status']=='FAILED' for v in state['jobs'].values()) else 'COMPLETE' if complete and final else 'WAIT_PHASE2_SELECTION' if complete else 'EVALUATING';state['heartbeat_utc']=now();atomic(WORK/'state.json',state)
   if complete and final:return 0
   time.sleep(20)
  atomic(WORK/'DEADLINE.json',dict(status='FINITE_72H_CONTROLLER_LIMIT',utc=now(),running_native_jobs_preserved=True));return 5

def supervise():
 if socket.gethostname()!=HOST:raise ValueError('H20-4 only')
 WORK.mkdir(parents=True,exist_ok=True)
 with (WORK/'keeper.lock').open('a') as lock:
  fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB);child=None;child_id=None;restarts=0;deadline=time.monotonic()+72*3600
  while time.monotonic()<deadline:
   state=read(WORK/'state.json')
   if state.get('phase') in ('COMPLETE','COMPLETE_WITH_FAILURES'):return 0
   if child is not None and child.poll() is None:
    try:age=time.time()-datetime.datetime.fromisoformat(state['heartbeat_utc']).timestamp()
    except (KeyError,ValueError):age=0
    if age>1200 and same(child_id):os.kill(child.pid,signal.SIGTERM);child.wait(timeout=15)
   if child is None or child.poll() is not None:
    if child is not None:restarts+=1
    if restarts>3:atomic(WORK/'keeper.json',dict(status='FAILED_RESTART_LIMIT',utc=now()));return 4
    with (WORK/('controller_'+str(time.time_ns())+'.log')).open('x') as out:child=subprocess.Popen([sys.executable,'-B','-u',str(Path(__file__)),'--run'],cwd=ROOT,stdin=subprocess.DEVNULL,stdout=out,stderr=subprocess.STDOUT,start_new_session=True)
    child_id=identity(child.pid,str(Path(__file__)))
   atomic(WORK/'keeper.json',dict(status='RUNNING',pid=os.getpid(),controller=child_id,restarts=restarts,utc=now()));time.sleep(15)
  atomic(WORK/'keeper.json',dict(status='FINITE_72H_KEEPER_LIMIT',utc=now(),running_native_jobs_preserved=True));return 5
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--run',action='store_true');p.add_argument('--supervise',action='store_true');a=p.parse_args();raise SystemExit(supervise() if a.supervise else run())
