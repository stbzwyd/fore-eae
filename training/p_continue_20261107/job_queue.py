"""One approved P continuation, reserving only idle A100-2 cards; no preemption."""
from pathlib import Path
import argparse,fcntl,json,os,socket,subprocess,sys,time
H=Path(__file__).resolve().parent;E=H.parents[1];W=H/'runtime'
sys.path[:0]=[str(E/'eval/gpu_pool_20261104')]
import common as c
import admission
HOST=c.host_key();PY='/data/yandong.wang/workspace/shared/envs/openpi-fore-v2/bin/python'
def read(p):return c.read(p)
def put(p,v):return c.atomic(p,v)
def live(d):
 if c.alive(read(d/'STARTED.json').get('owner',{})):return True
 t=read(d/'TRAINER_PID.json')
 try:return Path('/proc',str(t['pid']),'cmdline').read_bytes().decode().split('\0')[:-1]==t['argv']
 except (OSError,KeyError):return False

def lease(gpu):
 hs=[]
 try:
  for root in [E/'validation/gpu_pool_20261104/host_gpu_locks'/socket.gethostname(),E/'validation/a100_pool_20261104/locks'/socket.gethostname()]:
   root.mkdir(exist_ok=True,parents=True);f=(root/f'gpu{gpu}.lock').open('a');hs.append(f);fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
  if gpu not in c.gpu_snapshot()['idle_gpu_indices']:raise BlockingIOError()
  return hs
 except BlockingIOError:
  for f in hs:f.close()
  return []

def state(phase,**kw):
 metric=read(W/'STEP.json');put(W/'CURRENT.json',dict(phase=phase,host=HOST,utc=c.utc(),owner=c.identity(os.getpid()),step=metric.get('step',4000),total=9000,metrics=metric.get('metrics'),**kw))

def run():
 assert HOST=='a100-2',HOST
 W.mkdir(exist_ok=True,parents=True)
 with (W/'queue.lock').open('a') as lock:
  fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
  for attempt in range(4):
   d=W/'jobs'/f'attempt{attempt}';exitv=read(d/'EXIT.json')
   if exitv:
    if exitv.get('returncode')==0:
     cp=E/'checkpoints/pi05_aloha_full_base/pnext_20261107_plain_s42_to9000/9000'
     if not all((cp/n).is_file() for n in ['_CHECKPOINT_METADATA','params/_METADATA','train_state/_METADATA']):raise RuntimeError('Successful exit without complete checkpoint')
     state('COMPLETE',checkpoint=str(cp),attempt=attempt);put(W/'TERMINAL.json',dict(status='COMPLETE',utc=c.utc(),checkpoint=str(cp),exit=exitv));return
    if any(W.glob('NONFINITE*')):break
    continue
   start=read(d/'STARTED.json')
   if start:
    while live(d):state('RUNNING_P4000_TO9000',gpus=start['gpus'],child=start['owner'],attempt=attempt);time.sleep(20)
    if (d/'EXIT.json').exists():return run_after_exit()
    put(d/'EXIT.json',dict(returncode=None,utc=c.utc(),reason='Original durable runner and trainer disappeared'));continue
   while not read(W/'SOURCE_READY.json').get('status')=='READY':state('WAIT_SOURCE_COPY',gpus=[]);time.sleep(10)
   held={}
   try:
    while len(held)<4:
     if admission.allow_new_work():
      for gpu in c.gpu_snapshot()['idle_gpu_indices']:
       if gpu in held:continue
       hs=lease(gpu)
       if hs:held[gpu]=hs
       if len(held)==4:break
     state('WAIT_FOUR_IDLE_GPUS',gpus=[],reserved_idle_gpus=sorted(held),note='CPU file leases only; existing GPU workers untouched')
     if len(held)<4:time.sleep(2)
    cards=sorted(held)
    if not set(cards).issubset(c.gpu_snapshot()['idle_gpu_indices']):raise RuntimeError('A reserved card acquired another GPU process; no process was stopped')
    hs=[h for value in held.values() for h in value];d.mkdir(parents=True,exist_ok=True)
    env=dict(os.environ,CUDA_VISIBLE_DEVICES=','.join(map(str,cards)),OMP_NUM_THREADS='8',OPENBLAS_NUM_THREADS='1',WANDB_MODE='disabled',CRAFT_PROGRESS_PATH=str(W/'STEP.json'),CRAFT_LOCK_FDS=','.join(str(h.fileno()) for h in hs),PYTHONDONTWRITEBYTECODE='1')
    cmd=[PY,'-B','-u',str(H/'launch.py')]
    runner=['python3','-B',str(E/'training/scaleup_20261104/train_runner.py'),'--directory',str(d),'--',*cmd]
    with (d/'native.log').open('a') as log:p=subprocess.Popen(runner,env=env,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,pass_fds=tuple(h.fileno() for h in hs),start_new_session=True)
    start=dict(owner=c.identity(p.pid),host=HOST,gpus=cards,utc=c.utc(),command=cmd);put(d/'STARTED.json',start)
    while live(d):state('RUNNING_P4000_TO9000',gpus=cards,child=start['owner'],attempt=attempt);time.sleep(20)
   finally:
    for value in held.values():
     for h in value:h.close()
   return run_after_exit()
  state('FAILED',gpus=[],reason='Four distinct failures or nonfinite parameters; originals preserved');put(W/'TERMINAL.json',dict(status='FAILED',utc=c.utc()))

def run_after_exit():
 # Queue guard closes at process return; next supervisor pass adopts exact receipts.
 return

def supervise():
 with (W/'supervisor.lock').open('a') as guard:
  fcntl.flock(guard,fcntl.LOCK_EX|fcntl.LOCK_NB)
  failures=0
  for cycle in range(7*24*180):
   if read(W/'TERMINAL.json').get('status') in ['COMPLETE','FAILED']:return
   with (W/f'controller_{time.time_ns()}.log').open('x') as log:p=subprocess.Popen(['python3','-B','-u',str(H/'job_queue.py'),'--run'],stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
   born=time.time()
   while p.poll() is None:
    put(W/'WATCH.json',dict(utc=c.utc(),pid=p.pid,controller_failures=failures))
    current=read(W/'CURRENT.json')
    try:heartbeat=__import__('datetime').datetime.fromisoformat(current['utc']).timestamp()
    except (KeyError,ValueError):heartbeat=born
    if time.time()-max(born,heartbeat)>1200:
     p.terminate()
     try:p.wait(timeout=10)
     except subprocess.TimeoutExpired:p.kill();p.wait()
     break
    time.sleep(20)
   if p.returncode:failures+=1
   if failures>=3:put(W/'NEEDS_ATTENTION.json',dict(utc=c.utc(),reason='Controller failed3times; live trainer retained'));return
   time.sleep(5)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--run',action='store_true');p.add_argument('--supervise',action='store_true');a=p.parse_args();supervise() if a.supervise else run()
