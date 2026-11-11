"""Low priority A100 probes; shared durable GPU locks, finite retry, no preemption."""
import argparse,fcntl,hashlib,importlib.util,os,sys,time
from pathlib import Path
H=Path(__file__).resolve().parent;E=H.parents[1];W=E/'validation/selectivity_20261110'
s=importlib.util.spec_from_file_location('selectivity_base',E/'eval/coverage_20261109/controller.py');b=importlib.util.module_from_spec(s);s.loader.exec_module(b)
b.W=W;b.N=W/'nodes'/b.HOST;b.HERE=H;b.__file__=str(H/'controller.py');c=b.c
def ready(j):
 cp=Path(j['checkpoint']);d=c.read(j['descriptor']);p=Path(d['panel'])
 return (cp/'params/_METADATA').is_file() and (cp/'_CHECKPOINT_METADATA').is_file() and (cp/'assets').is_dir() and p.is_file() and hashlib.sha256(p.read_bytes()).hexdigest()==d['panel_sha256']
b.checkpoint_ready=ready
def run():
 if b.HOST not in ('a100-1','a100-2','a100-3'):raise ValueError('Selectivity uses existing A100 checkpoints only')
 b.N.mkdir(parents=True,exist_ok=True)
 with (b.N/'queue.lock').open('a') as lock:
  fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB);jobs=c.read(W/('ACTIVE_MANIFEST.json' if (W/'ACTIVE_MANIFEST.json').exists() else 'MANIFEST.json'))['jobs']
  while True:
   states={j['name']:b.refresh(j) for j in jobs};pending=[j for j in jobs if states[j['name']]['status']=='PENDING']
   active=sum(s['status']=='RUNNING' and s.get('host')==b.HOST for s in states.values())
   free=c.gpu_snapshot()['idle_gpu_indices'] if pending and active<1 and b.admission.allow_new_work() else []
   blocked={j['name']:b.dispatch_policy.higher_pending(j,b.HOST) for j in pending}
   for j in sorted(pending,key=b.dispatch_policy.sort_key):
    if not free:break
    if b.launch(j,states[j['name']],free[0]):break
   c.atomic(b.N/'CURRENT.json',dict(utc=c.utc(),host=b.HOST,owner=c.identity(os.getpid()),phase='LOW_PRIORITY_RUNNING_OR_WAITING',jobs=states,
    waiting_for_higher_priority=blocked,purpose='Offline core boundary-proxy only; no simulation or held8 result',max_active_on_host=1))
   if all(s['status'] in ('COMPLETE','FAILED') for s in states.values()):return
   time.sleep(20)
b.run=run
if __name__=='__main__':
 sys.path.insert(0,str(E/'eval/queue_cleanup_20261111'))
 from retirement_policy import guard as retirement_guard
 retirement_guard('selectivity')
 p=argparse.ArgumentParser();p.add_argument('--run',action='store_true');p.add_argument('--supervise',action='store_true');a=p.parse_args();b.supervise() if a.supervise else run()
