"""Finite same-machine evaluation batch; native EAE does the simulation and policy work."""
import argparse,datetime,fcntl,hashlib,json,os,socket,subprocess,sys,time,uuid
from pathlib import Path
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[1];WORK=HERE/'runtime';BATCH='a100_round2_20261030_v1';HOST='deepx-a100-40g-3'
def now():return datetime.datetime.now(datetime.timezone.utc).isoformat()
def read(p,default=None):
 try:return json.loads(Path(p).read_text())
 except FileNotFoundError:return {} if default is None else default
def atomic(p,v):
 p=Path(p);p.parent.mkdir(exist_ok=True,parents=True);q=p.with_name(p.name+'.'+uuid.uuid4().hex+'.tmp');q.write_text(json.dumps(v,indent=2)+'\n');os.replace(q,p)
def ident(pid):
 try:
  p=Path('/proc')/str(pid);s=(p/'stat').read_text().rsplit(')',1)[1].split();argv=[x.decode() for x in (p/'cmdline').read_bytes().split(b'\0') if x];return dict(pid=pid,ticks=int(s[19]),uid=p.stat().st_uid,argv=argv,state=s[0],script=str(HERE/'runner.py') if str(HERE/'runner.py') in argv else None)
 except OSError:return None
def same(v):
 w=ident(v['pid']) if v else None
 return w is not None and w['state']!='Z' and all(w[k]==v[k] for k in ['ticks','uid']) and (v['script'] in w['argv'] if v.get('script') else w['argv']==v['argv'])
def collect(registry,job,status,folder):
 cmd=['/usr/bin/python3','-B',str(ROOT/'eval/evaluation_provenance_20261030.py'),'--registry',str(registry),'--job',job['name'],'--status',status];r=subprocess.run(cmd,capture_output=True,text=True,timeout=120);atomic(folder/('PROVENANCE_'+status+'.json'),dict(returncode=r.returncode,stdout=r.stdout,stderr=r.stderr))
 entry=dict(evaluation_id=job['name']+'/'+status,name=job['name'],status=status,eval_machine='a100-3',eval_batch=BATCH,sources=[str(registry),str(folder/('PROVENANCE_'+status+'.json'))],seed=job['training_seed'],model=job['case'],panel=job['panel'],noise_replicate=job['replicate']);p=folder/('LEDGER_'+status+'.json');atomic(p,entry);r=subprocess.run(['/usr/bin/python3','-B',str(ROOT/'eval/results_ledger_20261030.py'),'append','--input',str(p)],capture_output=True,text=True,timeout=60);atomic(folder/('LEDGER_APPEND_'+status+'.json'),dict(returncode=r.returncode,stdout=r.stdout,stderr=r.stderr))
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
 for i in range(7):
  if rows[i][1] in active or int(rows[i][2])>256:continue
  with (ROOT/'validation/recovery_20261026'/('gpu'+str(i)+'.lock')).open('a') as f:
   try:fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB);free.append(i)
   except BlockingIOError:pass
 return free,rows
def run():
 if socket.gethostname()!=HOST:raise ValueError('A100-3 only')
 WORK.mkdir(exist_ok=True)
 with (WORK/'controller.lock').open('a') as guard:
  fcntl.flock(guard,fcntl.LOCK_EX|fcntl.LOCK_NB);manifest=read(HERE/'manifest.json');state=read(WORK/'state.json',dict(jobs={},smoke_peak_MiB={}))
  while True:
   state.update(pid=os.getpid(),heartbeat_utc=now(),batch_id=BATCH,machine='a100-3');free,rows=gpus()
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
   manifest=read(HERE/'manifest.frozen.json');formal=[j for j in manifest['jobs'] if not j.get('smoke')]
   for job in formal:
    rec=state['jobs'].get(job['name'],{})
    if rec.get('status')!='RUNNING':continue
    if same(rec['runner']):continue
    d=Path(rec['attempt_dir']);actual=read(d/'job.json');ex=read(d/'EXIT.json');error=None
    try:
     if ex.get('returncode')!=0:raise ValueError('Native launch exit is nonzero/missing: '+str(ex))
     summary=check(actual);rec.update(status='COMPLETE',finished_utc=now(),summary=summary,actual_name=actual['name'])
    except ValueError as e:error=str(e);rec.update(status='FAILED' if rec.get('attempt',0)>=2 else 'RETRY_PENDING',error=error,finished_utc=now())
    collect(d/'registry.json',actual,'TECHNICAL_FAILURE' if error else 'COMPLETE',d);atomic(d/'TERMINAL.json',rec)
   free,_=gpus();e0_waiting=any(j['kind']=='e0' and state['jobs'].get(j['name'],{}).get('status') not in ['COMPLETE','FAILED'] for j in formal)
   for job in formal:
    if not free:break
    rec=state['jobs'].get(job['name'],{})
    if rec.get('status') in ['RUNNING','COMPLETE','FAILED']:continue
    if job['kind']=='e1' and e0_waiting:continue
    try:actual=panels(job)
    except Exception as e:state.setdefault('waiting_errors',{})[job['name']]=str(e);continue
    if actual is None:state.setdefault('waiting_errors',{})[job['name']]='WAIT_MANIFEST';continue
    attempt=rec.get('attempt',-1)+1;actual=dict(actual)
    if attempt:actual.update(name=job['name']+'_retry'+str(attempt),out=str(ROOT/'eval/results'/(job['name']+'_retry'+str(attempt))))
    d=WORK/'attempts'/job['name']/('attempt'+str(attempt));d.mkdir(exist_ok=False,parents=True);atomic(d/'job.json',actual);atomic(d/'registry.json',dict(batch_id=BATCH,machine='a100-3',jobs=[actual]));gpu=free.pop(0);cmd=['setsid','nohup','/usr/bin/python3','-B','-u',str(HERE/'runner.py'),'--attempt-dir',str(d),'--job',str(d/'job.json'),'--gpu',str(gpu),'--sims',str(state['sims_per_gpu'])]
    with (d/'runner.log').open('x') as out:p=subprocess.Popen(cmd,cwd=ROOT,env=dict(os.environ,OMP_NUM_THREADS='8'),stdin=subprocess.DEVNULL,stdout=out,stderr=subprocess.STDOUT)
    state['jobs'][job['name']]=dict(status='RUNNING',attempt=attempt,attempt_dir=str(d),runner=ident(p.pid),gpu=gpu,started_utc=now(),actual_name=actual['name']);atomic(WORK/'state.json',state)
   complete=all(state['jobs'].get(j['name'],{}).get('status') in ['COMPLETE','FAILED'] for j in formal)
   state['phase']='COMPLETE_WITH_FAILURES' if complete and any(r['status']=='FAILED' for r in state['jobs'].values()) else 'COMPLETE' if complete else 'E0_RUNNING' if e0_waiting else 'WHOLE_RUNNING_OR_WAIT_MANIFEST';atomic(WORK/'state.json',state)
   if complete:return 0
   time.sleep(15)
def supervise():
 WORK.mkdir(exist_ok=True)
 with (WORK/'keeper.lock').open('a') as f:
  fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB);child=None;restarts=0;deadline=time.monotonic()+72*3600
  while time.monotonic()<deadline:
   s=read(WORK/'state.json')
   if s.get('phase') in ['COMPLETE','COMPLETE_WITH_FAILURES','SMOKE_TECHNICAL_FAILURE']:return 0
   if child is None or child.poll() is not None:
    if child:restarts+=1
    if restarts>3:atomic(WORK/'keeper.json',dict(status='FAILED_RESTART_LIMIT',utc=now()));return 4
    with (WORK/('controller_'+str(time.time_ns())+'.log')).open('x') as out:child=subprocess.Popen([sys.executable,'-B','-u',str(Path(__file__)),'--run'],cwd=ROOT,stdin=subprocess.DEVNULL,stdout=out,stderr=subprocess.STDOUT,start_new_session=True)
   atomic(WORK/'keeper.json',dict(status='RUNNING',pid=os.getpid(),controller=ident(child.pid),restarts=restarts,utc=now()));time.sleep(10)
  return 5
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--run',action='store_true');p.add_argument('--supervise',action='store_true');a=p.parse_args();raise SystemExit(supervise() if a.supervise else run())
