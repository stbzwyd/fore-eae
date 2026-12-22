"""NEW four-arm controller: adopts live E4 unchanged, then press43, CFG, bridge-v2."""
import argparse,fcntl,json,os,subprocess,sys,time
from pathlib import Path
import train_queue as frozen
HERE=frozen.HERE;ROOT=frozen.ROOT;WORK=frozen.WORK;old=frozen.old;PY=frozen.PY
RELEASE=WORK/'RELEASE_R2.json'
class Queue(frozen.Queue):
 def __init__(self,release):
  super().__init__(old.read(WORK/'RELEASE.json'));self.revision=release;self.plan=release['plan']
  self.state.setdefault('slots',{}).setdefault('press43','WAIT_READY')
  self.state['controller_revision']='r2_press43_20261029';self.state['execution_order']=self.plan['order']
 def sources(self):
  super().sources()
  for p,h in self.revision['source_sha256'].items():
   if frozen.sha(p)!=h:raise ValueError('R2 frozen source changed: '+p)
  for p,v in self.revision['press_data_stats'].items():
   s=Path(p).stat()
   if [s.st_size,s.st_mtime_ns]!=v:raise ValueError('Matched press42 data changed: '+p)
 def register(self,slot):
  if slot['arm']!='press43':return super().register(slot)
  target=WORK/'registrations/press43.json';ready=old.read(target if target.exists() else Path(slot['ready']))
  if ready.get('status')!='PASS':return None
  if ready['arm']!='press43' or ready['name']!=slot['name'] or ready['recipe']!={**ready['recipe'],'seed':43,'steps':5000,'batch_size':64,'fsdp_devices':8,'cf_fraction':.25}:raise ValueError('Not the authorized press43 recipe')
  for p,h in ready['source_sha256'].items():
   if frozen.sha(p)!=h:raise ValueError('Press43 READY source changed: '+p)
  if frozen.sha(ready['plan_receipt'])!=ready['plan_receipt_sha256']:raise ValueError('Press43 plan receipt changed')
  if not target.exists():old.atomic(target,ready)
  self.state.setdefault('registered',{})['press43']=dict(name=ready['name'],receipt=str(target),sha256=frozen.sha(target));self.state['slots']['press43']='READY';return ready
 def complete_proof(self,job,folder,exp,rows):
  proof=super().complete_proof(job,folder,exp,rows)
  if job['arm']=='press43':
   proof.update(seed=43,source_release_path=str(RELEASE),source_release_sha256=frozen.sha(RELEASE));old.atomic(folder/'COMPLETION.json',proof)
  return proof
def supervise():
 folder=WORK/'keeper_r2';folder.mkdir(exist_ok=True)
 with (folder/'keeper.lock').open('a') as lock:
  fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB);cmd=[sys.executable,'-B','-u',str(Path(__file__).resolve()),'--run'];child=None;restarts=0;deadline=time.monotonic()+36*3600
  while time.monotonic()<deadline:
   state=old.read(WORK/'state.json')
   if state.get('controller_revision')=='r2_press43_20261029' and state.get('phase') in ['COMPLETE','COMPLETE_WITH_FAILURES']:return 0
   active=old.find_exact(cmd)
   if not active:
    if child:restarts+=1
    if restarts>3:old.atomic(folder/'state.json',dict(status='FAILED_RESTART_LIMIT',utc=old.now()));return 4
    with (folder/('controller_'+str(time.time_ns())+'.log')).open('x') as log:child=subprocess.Popen(cmd,cwd=ROOT,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
    active=old.identity(child.pid)
   old.atomic(folder/'state.json',dict(status='RUNNING',keeper=old.identity(os.getpid()),controller=active,restarts=restarts,heartbeat_utc=old.now()));time.sleep(10)
  return 5
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--run',action='store_true');p.add_argument('--supervise',action='store_true');a=p.parse_args()
 if a.supervise:raise SystemExit(supervise())
 if a.run:raise SystemExit(Queue(old.read(RELEASE)).run())
 print(json.dumps(dict(status='PLAN_ONLY',gpu=False,writes=False,plan=old.read(RELEASE)['plan'])))
