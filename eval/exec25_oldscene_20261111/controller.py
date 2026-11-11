"""Authorized finite execute25 diagnostic using existing durable idle GPU leases."""
import argparse,fcntl,importlib.util,os,time,traceback
import report
from pathlib import Path
H=Path(__file__).resolve().parent;E=H.parents[1];W=E/'validation/exec25_oldscene_20261111'
s=importlib.util.spec_from_file_location('exec25_base',E/'eval/coverage_20261109/controller.py');b=importlib.util.module_from_spec(s);s.loader.exec_module(b)
b.W=W;b.N=W/'nodes'/b.HOST;b.HERE=H;b.__file__=str(H/'controller.py');c=b.c
SMOKE='exec25_B0__beat_block_hammer'
def smoke_check():
 p=W/'results/B0/beat_block_hammer/episodes/beat_block_hammer/episode000/result.json'
 r=c.read(p)
 if not r:return False
 calls=[x['command_index'] for x in r.get('calls',[])]
 ok=bool(r.get('complete') and r.get('execute_steps')==25 and len(calls)>=2 and calls[0]==0 and all(y-x==25 for x,y in zip(calls,calls[1:])))
 c.atomic(W/'SMOKE.json',dict(passed=ok,source=str(p),command_indices=calls,execute_steps=r.get('execute_steps'),episodes=1,utc=c.utc(),checkpoint=r.get('checkpoint'),steps=r.get('steps'),success=r.get('success'),actual_host=r.get('actual_host')))
 return ok
def ready(j):
 cp=Path(j['checkpoint']);return (cp/'params/_METADATA').is_file() and (cp/'_CHECKPOINT_METADATA').is_file() and (cp/'assets').is_dir()
b.checkpoint_ready=ready
original_refresh=b.refresh
def refresh(j):
 r=original_refresh(j)
 if r['status']=='PENDING' and j['name']!=SMOKE:
  if not smoke_check():r['status']='WAIT_EXEC25_SMOKE'
  elif not c.read(W/'DISPATCH_RELEASE.json').get('release'):r['status']='WAIT_FULL_RELEASE'
 return r
b.refresh=refresh
def run():
 if b.HOST not in ('a100-1','a100-2','a100-3'):raise ValueError('A100 only')
 b.N.mkdir(parents=True,exist_ok=True)
 with (b.N/'queue.lock').open('a') as lock:
  fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB);jobs=c.read(W/'MANIFEST.json')['jobs']
  last_report=0
  while True:
   states={j['name']:b.refresh(j) for j in jobs};pending=[j for j in jobs if states[j['name']]['status']=='PENDING' and j['assigned_host']==b.HOST]
   free=c.gpu_snapshot()['idle_gpu_indices'] if pending and b.admission.allow_new_work() else []
   for j in sorted(pending,key=lambda j: j['priority']):
    if not free:break
    if b.launch(j,states[j['name']],free[0]):free.pop(0)
   c.atomic(b.N/'CURRENT.json',dict(utc=c.utc(),host=b.HOST,owner=c.identity(os.getpid()),phase='RUNNING_OR_WAITING',jobs=states,purpose='Authorized execute25 diagnostic,480 original historical scenes; no training'))
   finished=all(x['status'] in ('COMPLETE','FAILED','PAUSED_BY_USER') for x in states.values())
   if b.HOST=='a100-3' and (time.time()-last_report>180 or finished):
    try:report.collect()
    except Exception:c.atomic(W/'REPORT_ERROR.json',dict(utc=c.utc(),error=traceback.format_exc()))
    last_report=time.time()
   if finished:return
   time.sleep(20)
b.run=run
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--run',action='store_true');p.add_argument('--supervise',action='store_true');a=p.parse_args();b.supervise() if a.supervise else run()
