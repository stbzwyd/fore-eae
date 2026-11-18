"""Finite 5 expert gates -> 15 model/task pairs; no training, no new research jobs."""
from reorder_common import *
import fcntl,importlib.util,socket,subprocess,sys,time,traceback
sys.path.insert(0,str(E/'eval'));import eae_launch
s=importlib.util.spec_from_file_location('leases',E/'eval/coverage_20261109/controller.py');pool=importlib.util.module_from_spec(s);s.loader.exec_module(pool)

def run():
 if (W/'STOP_REQUEST.json').exists():return
 root=W/'nodes'/socket.gethostname();root.mkdir(parents=True,exist_ok=True)
 with (W/'controller.lock').open('a') as lock:
  fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
  waiting_since=time.monotonic()
  # Wait for already started pilots, never run the same scene concurrently.
  while True:
   if (W/'STOP_REQUEST.json').exists():return
   try:
    pilot=(root/'pilot.lock').open('a');fcntl.flock(pilot,fcntl.LOCK_EX|fcntl.LOCK_NB);pilot.close();break
   except BlockingIOError:pilot.close();time.sleep(10)
  while not read(PRIOR/'PRIMARY_STEPCMD_COMPLETE.json').get('complete'):
   atomic(W/'STATUS.json',dict(utc=now(),status='WAIT_PRIMARY_STEPCMD',prior=read(PRIOR/'STATUS.json').get('status'),pid=os.getpid()))
   if time.monotonic()-waiting_since>72*3600:
    atomic(W/'STATUS.json',dict(utc=now(),status='WAIT_PRIOR_EXPIRED'));return
   time.sleep(60)
  stages=[[(m+'__'+t,'pair',(m,t)) for t in ['stack_blocks_three','blocks_ranking_rgb'] for m in MODELS]+[('click_bell','expert',None)],[(m+'__'+t,'pair',(m,t)) for t in ['click_bell','handover_block'] for m in MODELS]]
  deadline=time.monotonic()+72*3600;failed=[]
  for stage,jobs in enumerate(stages):
   if (W/'STOP_REQUEST.json').exists():return
   todo=[]
   for name,kind,payload in jobs:
    complete=read(W/'experts'/name/'FEASIBILITY_COMPLETE.json').get('complete',False) if kind=='expert' else read(W/'runs_contact_v2'/payload[0]/payload[1]/'COMPLETE.json').get('complete')
    if not complete:todo.append((name,kind,payload))
   running={}
   while todo or running:
    for name,(proc,handles,log,kind,payload) in list(running.items()):
     if proc.poll() is not None:
      ok=proc.returncode==0
      if kind=='expert':
       receipt=read(W/'experts'/name/'FEASIBILITY_COMPLETE.json')
       ok=ok and receipt.get('complete',False) and not any(r.get('technical_error') for r in receipt.get('rows',[]))
      if not ok:failed.append(name)
      atomic(root/(name+'.EXIT.json'),dict(returncode=proc.returncode,accepted=ok,utc=now()));log.close()
      for x in handles:x.close()
      del running[name]
    if failed:todo=[]
    for g in pool.c.gpu_snapshot()['idle_gpu_indices'] if todo and pool.admission.allow_new_work() else []:
     try:handles=pool.gpu_locks(g)
     except BlockingIOError:continue
     name,kind,payload=todo.pop(0);log=(root/(name+f'.{time.time_ns()}.log')).open('w');fds=tuple(x.fileno() for x in handles)
     base=dict(eae_launch.clean_environment(),CRAFT_LOCK_FDS=','.join(map(str,fds)))
     if kind=='expert':cmd=[str(eae_launch.SIM),'-B','-u',str(H/'experts.py'),'--task',name];env=eae_launch.sim_environment(base,g)
     else:cmd=['/usr/bin/python3','-B','-u',str(H/'run_pair.py'),'--model',payload[0],'--task',payload[1],'--gpu',str(g)];env=base
     proc=subprocess.Popen(cmd,cwd=E,env=env,stdout=log,stderr=subprocess.STDOUT,stdin=subprocess.DEVNULL,pass_fds=fds)
     running[name]=(proc,handles,log,kind,payload);atomic(root/(name+'.STARTED.json'),dict(utc=now(),pid=proc.pid,gpu=g,host=socket.gethostname(),kind=kind))
     if not todo:break
    atomic(W/'STATUS.json',dict(utc=now(),host=socket.gethostname(),pid=os.getpid(),status='DRAINING_AFTER_FAILURE' if failed else 'RUNNING',stage='reorder_feasibility' if stage==0 else 'reordered_model_closed_loop',running={n:p.pid for n,(p,_,_,_,_) in running.items()},pending=[x[0] for x in todo],failed=failed))
    if time.monotonic()>deadline and not running:failed.append('QUEUE_EXPIRED');break
    time.sleep(20)
   if failed:
    atomic(W/'STATUS.json',dict(utc=now(),status='STOPPED_GATE_OR_TECHNICAL_FAILURE',failed=failed,results_retained=True));return
  atomic(W/'STATUS.json',dict(utc=now(),status='COMPLETE'))
if __name__=='__main__':run()
