"""Independent closure queue, sharing the existing durable GPU leases."""
import argparse,fcntl,importlib.util,os,sys,time
from pathlib import Path
H=Path(__file__).resolve().parent;E=H.parents[1];W=E/'validation/closed_loop_20261110'
s=importlib.util.spec_from_file_location('closure_base',E/'eval/coverage_20261109/controller.py');b=importlib.util.module_from_spec(s);s.loader.exec_module(b)
b.W=W;b.N=W/'nodes'/b.HOST;b.HERE=H;b.__file__=str(H/'controller.py');c=b.c

def ready(j):
 cp=Path(j['checkpoint']);physical=(cp/'params/_METADATA').is_file() and (cp/'_CHECKPOINT_METADATA').is_file() and (cp/'assets').is_dir()
 if not physical:return False
 if not j['requires_verified_return']:return True
 r=c.read(j['verified_receipt']);return r.get('status')=='PARAMS_ASSETS_PROMOTED' and r.get('checkpoint')==str(cp)
b.checkpoint_ready=ready
sys.path.insert(0,str(H))
import b0_retry_20261110
import core_parallel_20261111 as parallel
previous_refresh=b.refresh
def refresh(job):
 override=parallel.parent_refresh(job)
 return override if override is not None else b0_retry_20261110.refresh(job,W,c,b.HOST,ready,previous_refresh)
b.refresh=refresh

def run():
 if b.HOST not in ('a100-1','a100-2','a100-3'):raise ValueError('Closure evaluation uses A100')
 b.N.mkdir(parents=True,exist_ok=True)
 with (b.N/'queue.lock').open('a') as lock:
  fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB);jobs=c.read(W/'MANIFEST.json')['jobs']+parallel.jobs()
  parallel.start_handoff_thread(b.HOST)
  while True:
   if b.HOST=='a100-2' and parallel.jobs():parallel.merge()
   states={j['name']:b.refresh(j) for j in jobs};pending=[j for j in jobs if states[j['name']]['status']=='PENDING' and b.dispatch_policy.target_host(j,b.HOST)==b.HOST]
   free=c.gpu_snapshot()['idle_gpu_indices'] if pending and b.admission.allow_new_work() else []
   for job in sorted(pending,key=b.dispatch_policy.sort_key):
    if not free:break
    if b.launch(job,states[job['name']],free[0]):free.pop(0)
   c.atomic(b.N/'CURRENT.json',dict(utc=c.utc(),host=b.HOST,owner=c.identity(os.getpid()),phase='RUNNING_OR_WAITING',jobs=states,
    purpose='R2 B0 / R1 no-CF / CF-unseen held160 original-task closure; no new training',all_running_preserved=True))
   if all(v['status'] in ('COMPLETE','FAILED','FROZEN_BY_USER','FROZEN','CANCELLED_BY_USER') for v in states.values()):return
   time.sleep(20)
b.run=run
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--run',action='store_true');p.add_argument('--supervise',action='store_true');a=p.parse_args();b.supervise() if a.supervise else run()
