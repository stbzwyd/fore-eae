"""Use real H20 idle cards for already-approved added8 and variant6 expert scenes."""
from pathlib import Path
import argparse,datetime,fcntl,json,os,socket,subprocess,sys,time
E=Path(__file__).resolve().parents[2];SHARED=Path('/data/yandong.wang/workspace/fore/h20_shared_20261104');W=SHARED/'validation/h20_scene_backfill_20261106'
sys.path[:0]=[str(E/'eval/gpu_pool_20261104'),str(E/'eval')];import common as c;import admission
HOST=c.host_key();R=E/'training/scaleup_20261104/train_runner.py';SIM=E.parents[2]/'benchmarks/envs/robotwin-sim/bin/python'
def read(p):return c.read(p)
def put(p,v):return c.atomic(p,v)
def live(d):
 if c.alive(read(d/'STARTED.json').get('owner',{})):return True
 t=read(d/'TRAINER_PID.json')
 try:return Path('/proc',str(t['pid']),'cmdline').read_bytes().decode().split('\0')[:-1]==t['argv']
 except (OSError,KeyError):return False

def run():
 assert HOST in ['h20-1','h20-2','h20-3','h20-4'];os.umask(0);N=W/'nodes'/HOST;N.mkdir(exist_ok=True,parents=True)
 with (N/'node.lock').open('a') as guard:
  fcntl.flock(guard,fcntl.LOCK_EX|fcntl.LOCK_NB)
  for _ in range(7*24*240):
   jobs=read(W/'MANIFEST.json')['jobs'];states={}
   for j in jobs:
    base=W/'jobs'/j['name'];terminal=read(base/'TERMINAL.json')
    if terminal:states[j['name']]=terminal;continue
    for attempt in range(4):
     d=base/('attempt'+str(attempt));start=read(d/'STARTED.json');ex=read(d/'EXIT.json')
     if ex:
      complete=read(Path(j['root'])/'runtime'/j['task']/'COMPLETE.json').get('complete')
      if ex.get('returncode')==0 and complete:
       terminal=dict(status='COMPLETE',host=start.get('host'),utc=c.utc(),task=j['task'],root=j['root']);put(base/'TERMINAL.json',terminal);states[j['name']]=terminal;break
      if attempt==3:
       terminal=dict(status='FAILED',host=start.get('host'),utc=c.utc(),exit=ex);put(base/'TERMINAL.json',terminal);states[j['name']]=terminal;break
      continue
     if start:
      if j.get('assigned_host')==HOST and not live(d):put(d/'EXIT.json',dict(returncode=None,utc=c.utc(),reason='Lost own runner and trainer'))
      progress=read(Path(j['root'])/'runtime'/j['task']/'progress.json');states[j['name']]=dict(status='RUNNING',host=start.get('host'),gpu=start.get('gpu'),accepted=len(progress.get('accepted',[])),rejected=len(progress.get('rejected',[])),root=j['root'],task=j['task']);break
     states[j['name']]=dict(status='PENDING',attempt=attempt);break
   free=c.gpu_snapshot()['idle_gpu_indices'] if admission.allow_new_work() else []
   for j in jobs:
    if j.get('assigned_host') != HOST:continue
    s=states[j['name']]
    if not free:break
    if s['status']!='PENDING':continue
    base=W/'jobs'/j['name'];base.mkdir(exist_ok=True,parents=True);handles=[]
    try:
     claim=(base/'job.lock').open('a');handles.append(claim);fcntl.flock(claim,fcntl.LOCK_EX|fcntl.LOCK_NB)
     # Cross-UID NFS metadata may be briefly stale; the held lease prevents duplicate starts.
     if any(read(p).get('host')==HOST and live(p.parent) for p in base.glob('attempt*/STARTED.json')):continue
     gpu=free[0];p=SHARED/'validation/gpu_pool_20261104/host_gpu_locks'/socket.gethostname()/f'gpu{gpu}.lock';p.parent.mkdir(exist_ok=True,parents=True);f=p.open('a');handles.append(f);fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
     if gpu not in c.gpu_snapshot()['idle_gpu_indices']:continue
     import eae_launch
     env=eae_launch.sim_environment(eae_launch.clean_environment(),gpu);tmp=SHARED/'tmp'/HOST.replace('h20-','s')/str(gpu);tmp.mkdir(exist_ok=True,parents=True)
     env.update(VK_ICD_FILENAMES='/etc/vulkan/icd.d/nvidia_icd.json',OMP_NUM_THREADS='6',OPENBLAS_NUM_THREADS='1',TMPDIR=str(tmp),CRAFT_LOCK_FDS=','.join(str(h.fileno()) for h in handles),PYTHONDONTWRITEBYTECODE='1',FORE_SCENE_LOG_DIR=str(W/'logs'/j['name']),FORE_POOL_LOG_ROOT=str(W/'logs'/j['name']))
     d=base/('attempt'+str(s['attempt']));d.mkdir(exist_ok=True)
     try:
      with (d/'LAUNCH_LEASE.json').open('x') as lease:json.dump(dict(host=HOST,gpu=gpu,utc=c.utc(),controller=c.identity(os.getpid())),lease)
     except FileExistsError:continue
     command=[str(SIM),'-B','-u',str(E/'eval/unseen_e0_20261106/worker.py'),'scene','--task',j['task'],'--scene-root',j['root']]
     runner=['/usr/bin/python3','-B',str(R),'--directory',str(d),'--',*command]
     if HOST in ['h20-3','h20-4']:runner=['bash',str(SHARED/'validation/gpu_pool_20261104/bootstrap/legacy_namespace.sh'),HOST,*runner]
     with (d/'native.log').open('a') as log:child=subprocess.Popen(runner,env=env,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,pass_fds=tuple(h.fileno() for h in handles),start_new_session=True)
     put(d/'STARTED.json',dict(owner=c.identity(child.pid),host=HOST,gpu=gpu,utc=c.utc(),command=command));free.pop(0)
    except BlockingIOError:pass
    finally:
     for h in handles:h.close()
   put(N/'CURRENT.json',dict(utc=c.utc(),host=HOST,owner=c.identity(os.getpid()),jobs=states,phase='RUNNING_SCENE_BACKFILL',models_evaluated_here=False))
   if all(s['status'] in ['COMPLETE','FAILED'] for s in states.values()):put(N/'FINISHED.json',dict(utc=c.utc(),jobs=states));return
   time.sleep(15)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--run',action='store_true');p.add_argument('--supervise',action='store_true');a=p.parse_args()
 if a.supervise:
  N=W/'nodes'/HOST;N.mkdir(exist_ok=True,parents=True)
  with (N/'supervisor.lock').open('a') as guard:
   fcntl.flock(guard,fcntl.LOCK_EX|fcntl.LOCK_NB)
   for retry in range(4):
    with (N/f'controller_{time.time_ns()}.log').open('x') as log:child=subprocess.Popen(['/usr/bin/python3','-B','-u',str(Path(__file__)),'--run'],stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
    while child.poll() is None:put(N/'WATCH.json',dict(utc=c.utc(),pid=child.pid,restarts=retry));time.sleep(20)
    if child.returncode==0:break
 else:run()
