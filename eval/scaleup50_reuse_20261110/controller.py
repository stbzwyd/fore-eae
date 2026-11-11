"""Finite historical50 queue using existing durable GPU claims."""
import argparse,fcntl,importlib.util,os,time
import technical_retry_20261111 as technical_retry
import deadline
from pathlib import Path
H=Path(__file__).resolve().parent;E=H.parents[1];W=E/'validation/scaleup50_reuse_20261110'
s=importlib.util.spec_from_file_location('historical50_base',E/'eval/coverage_20261109/controller.py');b=importlib.util.module_from_spec(s);s.loader.exec_module(b)
b.W=W;b.N=W/'nodes'/b.HOST;b.HERE=H;b.__file__=str(H/'controller.py');c=b.c
def first_ready(j):
 if j['task']=='adjust_bottle':return True
 p=W/'results'/j['model']/'adjust_bottle/episodes/adjust_bottle/episode000/result.json';r=c.read(p)
 return bool(r.get('complete') and r.get('checkpoint')==j['checkpoint'] and r.get('execute_steps')==50)
def ready(j):
 cp=Path(j['checkpoint']);return (cp/'params/_METADATA').is_file() and (cp/'_CHECKPOINT_METADATA').is_file() and (cp/'assets').is_dir() and first_ready(j)
b.checkpoint_ready=ready
original_refresh=b.refresh
def refresh(j):
 r=technical_retry.refresh(j,W,c,b.HOST,ready,original_refresh)
 if r['status']=='WAIT_VERIFIED_CHECKPOINT' and not first_ready(j):r['status']='WAIT_FIRST_EPISODE'
 return deadline.gate_state(j,r)
b.refresh=refresh
def run():
 if deadline.paused():return
 if b.HOST not in ('a100-1','a100-2','a100-3'):raise ValueError('A100 only')
 b.N.mkdir(parents=True,exist_ok=True)
 with (b.N/'queue.lock').open('a') as lock:
  fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB);jobs=c.read(W/'MANIFEST.json')['jobs']
  while True:
   if deadline.paused():return
   states={j['name']:b.refresh(j) for j in jobs};pending=[j for j in jobs if states[j['name']]['status']=='PENDING' and deadline.allow_new(j) and b.dispatch_policy.target_host(j)==b.HOST]
   free=c.gpu_snapshot()['idle_gpu_indices'] if pending and b.admission.allow_new_work() else []
   for j in sorted(pending,key=b.dispatch_policy.sort_key):
    if not free:break
    if b.launch(j,states[j['name']],free[0]):free.pop(0)
   c.atomic(b.N/'CURRENT.json',dict(utc=c.utc(),host=b.HOST,owner=c.identity(os.getpid()),phase='CLOSED_BY_DEADLINE' if deadline.expired() else 'RUNNING_OR_WAITING',jobs=states,deadline_utc=deadline.DEADLINE_UTC,purpose='Historical50 execute50; B0 baseline reused; no fresh-test claim'))
   if all(s['status'] in ('COMPLETE','FAILED','STOPPED_BY_DEADLINE','FROZEN_OUTSIDE_SCOPE') for s in states.values()):return
   time.sleep(20)
b.run=run
if __name__=='__main__':
 if deadline.paused():raise SystemExit(0)
 p=argparse.ArgumentParser();p.add_argument('--run',action='store_true');p.add_argument('--supervise',action='store_true');a=p.parse_args();b.supervise() if a.supervise else run()
