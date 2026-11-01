"""Finite H204 single-GPU expert feasibility -> ctrl/FM/bridge prototype campaign."""
from pathlib import Path
import argparse,datetime,fcntl,hashlib,json,os,signal,subprocess,sys,time,traceback
HERE=Path(__file__).resolve().parent;E=HERE.parents[1];sys.path.insert(0,str(E/'eval'))
import eae_launch
from g4_keeper import identity,signal_exact
FORE=next(p for p in E.parents if p.name=='fore');JAX=FORE.parent/'shared/envs/openpi-fore-v2/bin/python';SIM=FORE/'benchmarks/envs/robotwin-sim/bin/python'
BASE=E/'validation/craft_variant_r4_20261101'

def now():return datetime.datetime.now(datetime.timezone.utc).isoformat()
def atomic(p,v):eae_launch.atomic(p,v)
def state(phase,**kw):atomic(BASE/'craft_campaign_state_r4.json',dict(phase=phase,utc=now(),pid=os.getpid(),**kw))
def wait(child,label):
 while child.poll() is None:state(label,child=identity(child.pid));time.sleep(8)
 return child.returncode

def gpu_idle(gpu):
 r=subprocess.run(['nvidia-smi','--query-gpu=index,uuid,memory.used','--format=csv,noheader,nounits'],capture_output=True,text=True,check=True,timeout=12);rows=[x.strip().split(',') for x in r.stdout.splitlines()];chosen=[x for x in rows if int(x[0])==gpu];assert len(chosen)==1
 apps=subprocess.run(['nvidia-smi','--query-compute-apps=gpu_uuid,pid','--format=csv,noheader'],capture_output=True,text=True,check=True,timeout=12)
 return int(chosen[0][2])<=32 and not any(line.split(',')[0].strip()==chosen[0][1].strip() for line in apps.stdout.splitlines())

def run(gpu):
 BASE.mkdir(parents=True,exist_ok=True);lock=(BASE/'campaign.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
 manifest=HERE/'craft_manifest_r4.json';spec=json.loads(manifest.read_text());assert spec['dev_selection_status']=='PASS', 'Select checkpoint on dev before variant test';mh=hashlib.sha256(manifest.read_bytes()).hexdigest()
 sources={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in [HERE/'controller.py',HERE/'craft_worker_r4.py',HERE/'goal_r3.py',HERE.parent/'variant_task_20261029/controller_r3.py',Path(__file__),manifest]};release=BASE/'SOURCE_RELEASE_CRAFT_R4.json'
 if release.exists():assert json.loads(release.read_text())==sources,'Source bytes changed during finite campaign'
 else:atomic(release,sources)
 for m in spec['models'].values():
  assert (Path(m['checkpoint'])/'params').is_dir() and (Path(m['checkpoint'])/'assets').is_dir(),m
 glock=(E/'validation/recovery_20261026'/('gpu'+str(gpu)+'.lock')).open('a');
 while True:
  try:fcntl.flock(glock,fcntl.LOCK_EX|fcntl.LOCK_NB)
  except BlockingIOError:state('WAIT_GPU_COMMON_LOCK',gpu=gpu);time.sleep(20);continue
  if gpu_idle(gpu):break
  fcntl.flock(glock,fcntl.LOCK_UN);state('WAIT_GPU_COMPUTE_OR_MEMORY',gpu=gpu);time.sleep(20)
 env=dict(eae_launch.clean_environment(),OMP_NUM_THREADS='8');sim=eae_launch.sim_environment(env,gpu);serverenv=dict(env,CUDA_VISIBLE_DEVICES=str(gpu),JAX_PLATFORMS='cuda',XLA_PYTHON_CLIENT_PREALLOCATE='false',TMPDIR='/tmp')
 logs=BASE/'logs';logs.mkdir(exist_ok=True)
 def worker(phase,model,port=None,limit=None):
  command=[str(SIM),'-B','-u',str(HERE/'craft_worker_r4.py'),'--manifest',str(manifest),'--phase',phase,'--model',model]
  if port:command+=['--port',str(port)]
  if limit:command+=['--limit',str(limit)]
  path=logs/(model+('_smoke' if limit else '')+'_'+str(time.time_ns())+'.log')
  with path.open('x') as f:
   child=subprocess.Popen(command,cwd=HERE,env=sim,stdin=subprocess.DEVNULL,stdout=f,stderr=subprocess.STDOUT)
   state('EXPERT_SMOKE' if limit else 'EXPERT' if phase=='expert' else 'POLICY_'+model,gpu=gpu,child=identity(child.pid),command=command,log=str(path));rc=wait(child,'EXPERT_SMOKE' if limit else 'EXPERT' if phase=='expert' else 'POLICY_'+model)
  if rc:raise RuntimeError('worker exit '+str(rc)+'; '+str(path))
  return path
 worker('expert','expert',limit=12)
 first_rows=[json.loads(p.read_text()) for p in (BASE/'expert').glob('*/episode*/*/result.json')]
 if len(first_rows)<12 or any(not r['complete'] for r in first_rows):raise RuntimeError('Six-task smoke technical failure; inspect preserved results')
 worker('expert','expert')
 from report import publish
 publish(BASE,spec)
 for offset,(name,model) in enumerate(spec['models'].items()):
  summary=BASE/name/'summary.json'
  if summary.exists() and json.loads(summary.read_text()).get('complete'):continue
  port=62330+offset;ready=BASE/(name+'_server_'+str(time.time_ns())+'_ready.json');script=E/'eval'/('craft_serve_20261031.py' if model['service']=='craft' else 'eae_serve.py');command=[str(JAX),'-B','-u',str(script),'--checkpoint',model['checkpoint'],'--variant','check','--port',str(port),'--ready',str(ready)];server=None
  with (logs/(name+'_server_'+str(time.time_ns())+'.log')).open('x') as f:
   try:
    server=subprocess.Popen(command,cwd=E/'eval',env=serverenv,stdin=subprocess.DEVNULL,stdout=f,stderr=subprocess.STDOUT);pinned=identity(server.pid);deadline=time.monotonic()+1200
    while not ready.exists():
     if server.poll() is not None:raise RuntimeError('Server exited '+str(server.returncode))
     if time.monotonic()>deadline:raise RuntimeError('Server initialization exceeded1200sec')
     state('SERVER_INIT_'+name,server=pinned,command=command,ready=str(ready));time.sleep(5)
    worker('policy',name,port=port)
    publish(BASE,spec)
   finally:
    if server and server.poll() is None:signal_exact(pinned,signal.SIGTERM);server.wait(timeout=30)
 # Descriptive all16 and feasibility subset. Goal, hand and conjunction are independent reported fields.
 expert_rows={}
 for p in (BASE/'expert').glob('*/episode*/*/result.json'):
  r=json.loads(p.read_text());expert_rows[(r['task'],r['episode'],r['variant'])]=r
 results={}
 for name in ('expert',*spec['models']):
  rows=[json.loads(p.read_text()) for p in sorted((BASE/name).glob('*/episode*/*/result.json'))];feasible=[r for r in rows if expert_rows[(r['task'],r['episode'],r['variant'])].get('verdict',{}).get('constrained_success') is True]
  def counts(rs):return dict(n=len(rs),complete=sum(r['complete'] for r in rs),goal=sum(r.get('verdict',{}).get('original_goal_success') is True for r in rs),requested_hand_key_actions=sum(r.get('verdict',{}).get('requested_arm_key_actions') is True for r in rs),constrained_success=sum(r.get('verdict',{}).get('constrained_success') is True for r in rs),unknown=sum(r.get('verdict',{}).get('constrained_success') is None and r['complete'] for r in rs),technical_errors=sum(not r['complete'] for r in rs))
  results[name]={'all_fixed_cases':counts(rows),'expert_feasible_subset':counts(feasible),'by_variant':{v:counts([r for r in rows if r['variant']==v]) for v in ('standard','swap')}}
  for cell in [results[name]['all_fixed_cases'],results[name]['expert_feasible_subset'],*results[name]['by_variant'].values()]:
   cell['rates']={k:cell[k]/cell['n'] if cell['n'] else None for k in ('goal','requested_hand_key_actions','constrained_success')};cell['constrained_rate_is_lower_bound_if_unknown']=cell['unknown']>0
 valid=all(v['all_fixed_cases']['complete']==len(spec['cases']) and v['all_fixed_cases']['technical_errors']==0 for v in results.values());classified=all(v['all_fixed_cases']['unknown']==0 for v in results.values());terminal='COMPLETE' if valid and classified else 'COMPLETE_WITH_UNKNOWNS' if valid else 'COMPLETE_WITH_ERRORS'
 atomic(BASE/'COMPARISON_R2.json',dict(status=terminal,schedule_finished=True,valid_complete=valid,measurement_complete=valid and classified,utc=now(),manifest_sha256=mh,scope=spec['scope'],results=results,expert_label='observed primitive feasibility reference; not a mathematical upper bound'));state(terminal,schedule_finished=True,valid_complete=valid,measurement_complete=valid and classified,results=results)

def supervise(gpu):
 BASE.mkdir(parents=True,exist_ok=True);lock=(BASE/'craft_supervisor_r4.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
 for attempt in range(3):
  p=BASE/'craft_campaign_state_r4.json'
  if p.exists() and json.loads(p.read_text()).get('phase') in ('COMPLETE','COMPLETE_WITH_ERRORS','COMPLETE_WITH_UNKNOWNS'):return
  log=BASE/('supervisor_attempt'+str(attempt)+'_'+str(time.time_ns())+'.log')
  with log.open('x') as f:
   command=[sys.executable,'-B','-u',str(Path(__file__)),'--run','--gpu',str(gpu)];child=subprocess.Popen(command,stdin=subprocess.DEVNULL,stdout=f,stderr=subprocess.STDOUT,cwd=HERE)
   atomic(BASE/'craft_supervisor_state_r4.json',dict(status='RUNNING',utc=now(),pid=os.getpid(),child=identity(child.pid),attempt=attempt,log=str(log),command=command));rc=child.wait()
  if rc==0:
   current=json.loads((BASE/'craft_campaign_state_r4.json').read_text());atomic(BASE/'craft_supervisor_state_r4.json',dict(status=current['phase'],schedule_finished=current.get('schedule_finished',False),valid_complete=current.get('valid_complete',False),utc=now(),pid=os.getpid()));return
  atomic(BASE/'craft_supervisor_state_r4.json',dict(status='RETRY' if attempt<2 else 'FAILED',utc=now(),pid=os.getpid(),exit_code=rc,attempt=attempt,log=str(log)));time.sleep(10)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--gpu',type=int,default=0);group=p.add_mutually_exclusive_group(required=True);group.add_argument('--run',action='store_true');group.add_argument('--supervise',action='store_true');a=p.parse_args()
 try:(supervise if a.supervise else run)(a.gpu)
 except Exception:state('FAILED',error=traceback.format_exc());raise
