"""Small IOQ development queue; keep A100 whole-host training priority intact."""
import argparse,fcntl,importlib.util,json,os,socket,sys,time
from pathlib import Path
H=Path(__file__).resolve().parent;E=H.parents[1];W=E/'validation/ioq_20261109'
spec=importlib.util.spec_from_file_location('ioq_base_queue',E/'eval/coverage_20261109/controller.py')
b=importlib.util.module_from_spec(spec);spec.loader.exec_module(b)
sys.path.insert(0,str(E/'eval'));import coverage_drain_20261109 as drain
b.W=W;b.N=W/'nodes'/b.HOST;b.HERE=H;b.__file__=str(H/'controller.py')
c=b.c
dispatch_policy=b.dispatch_policy

def checkpoint_ready(job):
 cp=Path(job['checkpoint'])
 physical=(cp/'params/_METADATA').is_file() and (cp/'_CHECKPOINT_METADATA').is_file() and (cp/'assets').is_dir()
 if not physical:return False
 if not job.get('requires_verified_return'):return True
 r=c.read(job['verified_receipt'])
 return r.get('status')=='PARAMS_ASSETS_PROMOTED' and r.get('checkpoint')==str(cp)
b.checkpoint_ready=checkpoint_ready


def foreign_gpu_process(snapshot):
 for card in snapshot.get('cards',[]):
  for p in card.get('compute_processes',[]):
   try:
    if Path('/proc',str(p['pid'])).stat().st_uid != os.getuid():return True
   except OSError:pass
 return False

def capacity_rule(host, draining, acquired, foreign):
 if not draining or acquired:return 'ALLOW_SPARE_SINGLE_GPU'
 if host=='a100-2' and foreign:return 'ALLOW_A1002_SPARE_WHILE_FOREIGN_GPU_PREVENTS_EIGHT'
 return 'WAIT_CURVEALL_WHOLE_HOST'

def resource_gate(snapshot):
 acquired=c.read(E/'training/coverage_20261109/runtime/a100_curveall/BATCH_ASSIGNED.json').get('status')=='CHAINS_STARTED'
 return capacity_rule(b.HOST,drain.active(),acquired,foreign_gpu_process(snapshot))

def priority_waiting():
 cur=c.read(E/'validation/p_continue_20261107/nodes'/b.HOST/'CURRENT.json')
 return [name for name,s in cur.get('jobs',{}).items() if s.get('status')=='PENDING' and drain.allow_new('p_continue',b.HOST,{'name':name})]

original_gpu_locks=b.gpu_locks

def guarded_gpu_locks(gpu):
 handles=original_gpu_locks(gpu)
 if not resource_gate(c.gpu_snapshot()).startswith('ALLOW') or priority_waiting():
  for h in handles:h.close()
  raise BlockingIOError('Training or protected evaluation priority changed under lease')
 return handles
b.gpu_locks=guarded_gpu_locks


def run():
 if b.HOST not in ('a100-1','a100-2','a100-3'):raise ValueError('This fixed comparison uses the A100 frozen panel')
 N=b.N;N.mkdir(parents=True,exist_ok=True)
 with (N/'queue.lock').open('a') as lock:
  fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
  while True:
   jobs=c.read(W/'MANIFEST.json')['jobs']
   retired=c.read(W/'final_20261110/RETIREMENT.json').get('status')=='RETIRED_BY_USER'
   final={} if retired else c.read(W/'final_20261110/FINAL_MANIFEST.json')
   jobs+=final.get('jobs',[])
   assert all(j['panel']!='held8' or j.get('final_report_only') for j in jobs)
   states={j['name']:b.refresh(j) for j in jobs}
   frozen=c.read(W/'FREEZE_20261111.json').get('new_dispatch_allowed') is False
   pending=[] if frozen else [j for j in jobs if states[j['name']]['status']=='PENDING' and drain.allow_new('ioq',b.HOST,j)]
   snap=c.gpu_snapshot() if pending else {'cards':[],'idle_gpu_indices':[]}
   gate=resource_gate(snap);priority=priority_waiting();active=sum(s.get('status')=='RUNNING' and s.get('host')==b.HOST for s in states.values())
   free=snap['idle_gpu_indices'][:max(0,2-active)] if gate.startswith('ALLOW') and not priority and b.admission.allow_new_work() else []
   if b.original_core_needs_slot() and free:free=free[1:]
   for j in sorted(pending,key=dispatch_policy.sort_key):
    if not free:break
    if b.launch(j,states[j['name']],free[0]):free.pop(0)
   for j in jobs:states[j['name']]['purpose']=j['purpose']
   c.atomic(N/'CURRENT.json',dict(utc=c.utc(),host=b.HOST,owner=c.identity(os.getpid()),phase='RUNNING_OR_WAITING',
      jobs=states,resource_gate=gate,protected_pending=priority,max_concurrent_jobs=2,held8='LOCKED_FINAL_REPORT',
      no_new_curveall_slot_consumed=True))
   decision=c.read(W/'final_20261110/DECISION.json').get('status')
   if all(x['status'] in ('COMPLETE','FAILED','FROZEN','STOPPED_BY_USER','CANCELLED_BY_USER') for x in states.values()) and (retired or decision=='NO_ADVANCE' or final.get('jobs')):c.atomic(N/'ALL_TERMINAL.json',dict(utc=c.utc(),jobs=states));return
   time.sleep(20)
b.run=run
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--run',action='store_true');p.add_argument('--supervise',action='store_true');a=p.parse_args()
 b.supervise() if a.supervise else run()
