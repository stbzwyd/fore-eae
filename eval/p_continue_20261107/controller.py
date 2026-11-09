"""Finite benchmark queue for P9000, preserving all existing experiments."""
from pathlib import Path
import argparse,fcntl,json,os,socket,subprocess,sys,time
E=Path(__file__).resolve().parents[2];H=Path(__file__).resolve().parent;W=E/'validation/p_continue_20261107'
sys.path.insert(0,str(E/'eval/gpu_pool_20261104'));import common as c;import admission
sys.path.insert(0,str(E/'eval'));import coverage_drain_20261109 as coverage_drain
HOST=c.host_key()
N=W/'nodes'/HOST
def read(p):return c.read(p)
def put(p,v):return c.atomic(p,v)
def live(d):
 if c.alive(read(d/'STARTED.json').get('owner',{})):return True
 t=read(d/'TRAINER_PID.json')
 try:return Path('/proc',str(t['pid']),'cmdline').read_bytes().decode().split('\0')[:-1]==t['argv']
 except (OSError,KeyError):return False

def refresh(j):
 b=W/'jobs'/j['name'];term=read(b/'TERMINAL.json')
 if term:return term
 for a in range(4):
  d=b/f'attempt{a}';s=read(d/'STARTED.json');x=read(d/'EXIT.json')
  if x:
   summary=read(Path(j['summary']))
   if x.get('returncode')==0 and summary.get('valid_complete',summary.get('complete',False)):
    term=dict(status='COMPLETE',utc=c.utc(),host=s.get('host',HOST),gpu=s.get('gpu'),summary=summary);put(b/'TERMINAL.json',term);return term
   if a==3:
    term=dict(status='FAILED',utc=c.utc(),exit=x);put(b/'TERMINAL.json',term);return term
   continue
  if s:
   if s.get('host',HOST)==HOST and not live(d):put(d/'EXIT.json',dict(returncode=None,utc=c.utc(),reason='Owned worker disappeared'))
   return dict(status='RUNNING',host=s.get('host',HOST),gpu=s.get('gpu'),summary=read(Path(j['summary'])),owner=s.get('owner'),kind=j['kind'])
  return dict(status='PENDING',attempt=a)

def run():
 assert HOST in ['a100-1','a100-2'];N.mkdir(exist_ok=True,parents=True)
 with (N/'queue.lock').open('a') as guard:
  fcntl.flock(guard,fcntl.LOCK_EX|fcntl.LOCK_NB)
  while True:
   train=read(E/'training/p_continue_20261107/runtime/TERMINAL.json')
   if train.get('status')!='COMPLETE':
    put(N/'CURRENT.json',dict(phase='WAIT_P9000_TRAINING',host=HOST,utc=c.utc(),jobs={}));time.sleep(20);continue
   jobs=read(W/'MANIFEST.json')['jobs'];states={j['name']:refresh(j) for j in jobs};free=c.gpu_snapshot()['idle_gpu_indices'] if admission.allow_new_work() else []
   active=sum(x['status']=='RUNNING' and x.get('host')==HOST for x in states.values());capacity=max(0,8-active)
   held=read(E/'validation/unseen_e0_20261106/nodes'/HOST/'CURRENT.json')
   if any(v.get('status')=='PENDING' and coverage_drain.allow_new('unseen_held8',HOST,{'name':name}) for name,v in held.get('jobs',{}).items()):free=[]
   for j in sorted(jobs,key=lambda j:j['priority']):
    if not free or not capacity:break
    if j.get('assigned_host','a100-2')!=HOST:continue
    if not coverage_drain.allow_new('p_continue',HOST,j):continue
    s=states[j['name']]
    if s['status']!='PENDING':continue
    b=W/'jobs'/j['name'];b.mkdir(exist_ok=True,parents=True);handles=[]
    try:
     claim=(b/'job.lock').open('a');handles.append(claim);fcntl.flock(claim,fcntl.LOCK_EX|fcntl.LOCK_NB)
     if refresh(j)['status']!='PENDING':continue
     gpu=free.pop(0)
     for root in [E/'validation/gpu_pool_20261104/host_gpu_locks'/socket.gethostname(),E/'validation/a100_pool_20261104/locks'/socket.gethostname()]:
      root.mkdir(exist_ok=True,parents=True);f=(root/f'gpu{gpu}.lock').open('a');handles.append(f);fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
     if gpu not in c.gpu_snapshot()['idle_gpu_indices']:continue
     if not coverage_drain.allow_new('p_continue',HOST,j):continue
     d=b/f"attempt{s['attempt']}";d.mkdir(exist_ok=True)
     command=[x.replace('{gpu}',str(gpu)) for x in j['command']]
     if s['attempt'] and j.get('descriptor'):
      descriptor=read(Path(j['descriptor']));descriptor['resume_existing_output']=True;descriptor['port_base']+=s['attempt']*5000;put(d/'job.json',descriptor);command[command.index('--job')+1]=str(d/'job.json')
     env=dict(os.environ,OMP_NUM_THREADS='8',OPENBLAS_NUM_THREADS='1',PYTHONDONTWRITEBYTECODE='1',CRAFT_LOCK_FDS=','.join(str(f.fileno()) for f in handles),SCALE_EVAL_LOCK_FDS=','.join(str(f.fileno()) for f in handles))
     runner=['python3','-B',str(E/'training/scaleup_20261104/train_runner.py'),'--directory',str(d),'--',*command]
     with (d/'native.log').open('a') as log:child=subprocess.Popen(runner,env=env,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,pass_fds=tuple(f.fileno() for f in handles),start_new_session=True)
     put(d/'STARTED.json',dict(owner=c.identity(child.pid),host=HOST,gpu=gpu,utc=c.utc(),command=command));capacity-=1
    except BlockingIOError:pass
    finally:
     for f in handles:f.close()
   own={j['name']:states[j['name']] for j in jobs if j.get('assigned_host','a100-2')==HOST or states[j['name']].get('host')==HOST}
   put(N/'CURRENT.json',dict(phase='RUNNING_OR_WAITING',host=HOST,utc=c.utc(),jobs=own,
       paused_new_jobs=[j['name'] for j in jobs if states[j['name']]['status']=='PENDING' and not coverage_drain.allow_new('p_continue',HOST,j)],dispatch_policy=str(coverage_drain.POLICY)))
   if all(s['status'] in ['COMPLETE','FAILED'] for s in states.values()):put(W/'ALL_TERMINAL.json',dict(utc=c.utc(),jobs=states));return
   time.sleep(15)

def supervise():
 N.mkdir(exist_ok=True,parents=True)
 with (N/'supervisor.lock').open('a') as lock:
  fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
  for retry in range(4):
   with (N/f'controller_{time.time_ns()}.log').open('x') as log:p=subprocess.Popen(['python3','-B','-u',str(H/'controller.py'),'--run'],stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
   born=time.time()
   while p.poll() is None:
    current=read(N/'CURRENT.json')
    try:heartbeat=__import__('datetime').datetime.fromisoformat(current['utc']).timestamp()
    except (KeyError,ValueError):heartbeat=born
    if time.time()-max(born,heartbeat)>1200:
     p.terminate()
     try:p.wait(timeout=10)
     except subprocess.TimeoutExpired:p.kill();p.wait()
     break
    report=read(W/'REPORT_PROCESS.json')
    if HOST=='a100-2' and not c.alive(report):
     with (W/'report.log').open('a') as log:
      r=subprocess.Popen([str(E.parents[2]/'benchmarks/envs/robotwin-sim/bin/python'),'-B','-u',str(H/'report.py')],env=dict(os.environ,CUDA_VISIBLE_DEVICES=''),stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
     put(W/'REPORT_PROCESS.json',c.identity(r.pid))
    put(N/'WATCH.json',dict(utc=c.utc(),pid=p.pid,retry=retry));time.sleep(20)
   if p.returncode==0:return
  put(N/'NEEDS_ATTENTION.json',dict(utc=c.utc(),reason='Controller recovery exhausted; workers retained'))
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--run',action='store_true');p.add_argument('--supervise',action='store_true');a=p.parse_args();supervise() if a.supervise else run()
