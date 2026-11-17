"""Finite 5 expert gates -> 15 model/task pairs; no training, no new research jobs."""
from closed_common import *
import fcntl,importlib.util,socket,subprocess,sys,time,traceback,signal
sys.path.insert(0,str(E/'eval'));import eae_launch
s=importlib.util.spec_from_file_location('leases',E/'eval/coverage_20261109/controller.py');pool=importlib.util.module_from_spec(s);s.loader.exec_module(pool)

class AdoptedProcess:
 def __init__(self,pid):
  self.pid=pid;self.returncode=None
  self.birth=self._state()[1]
 def _state(self):
  try:
   tail=Path(f'/proc/{self.pid}/stat').read_text().rsplit(')',1)[1].split()
   return tail[0],tail[19]
  except FileNotFoundError:return None,None
 def poll(self):
  state,birth=self._state()
  if state not in (None,'Z') and birth==self.birth:return None
  self.returncode=0;return 0

def stop_owned_pair(pid):
 # Only used if the newly authorized Gate B detects bias in an adopted old wrapper.
 cmd=Path(f'/proc/{pid}/cmdline').read_bytes().replace(b'\0',b' ').decode()
 if str(H/'run_pair.py') not in cmd:raise RuntimeError('Refusing unrelated PID')
 children=[]
 def visit(parent):
  try:ids=Path(f'/proc/{parent}/task/{parent}/children').read_text().split()
  except FileNotFoundError:return
  for child in ids:visit(int(child));children.append(int(child))
 visit(pid)
 for child in children+[pid]:
  try:os.kill(child,signal.SIGTERM)
  except ProcessLookupError:pass
 return children+[pid]

def run():
 if (W/'STOP_REQUEST.json').exists():return
 root=W/'nodes'/socket.gethostname();root.mkdir(parents=True,exist_ok=True)
 with (W/'controller.lock').open('a') as lock:
  fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
  # Wait for already started pilots, never run the same scene concurrently.
  while True:
   if (W/'STOP_REQUEST.json').exists():return
   try:
    pilot=(root/'pilot.lock').open('a');fcntl.flock(pilot,fcntl.LOCK_EX|fcntl.LOCK_NB);pilot.close();break
   except BlockingIOError:pilot.close();time.sleep(10)
  stages=[[(t,'expert',None) for t in TASKS],[(m+'__'+t,'pair',(m,t)) for t in TASKS for m in MODELS]]
  deadline=time.monotonic()+72*3600;failed=[]
  for stage,jobs in enumerate(stages):
   if (W/'STOP_REQUEST.json').exists():return
   todo=[]
   for name,kind,payload in jobs:
    complete=read(W/'experts'/name/'VALIDATION_LATCH.json').get('status')=='PASS' if kind=='expert' else read(W/'runs'/payload[0]/payload[1]/'COMPLETE.json').get('complete')
    if not complete:todo.append((name,kind,payload))
   running={}
   if stage==1:
    for item in list(todo):
     name,kind,payload=item;receipt=read(root/(name+'.STARTED.json'));pid=receipt.get('pid')
     if not pid:continue
     try:cmd=Path(f'/proc/{pid}/cmdline').read_bytes().replace(b'\0',b' ').decode()
     except FileNotFoundError:continue
     if str(H/'run_pair.py') not in cmd or f'--model {payload[0]}' not in cmd or f'--task {payload[1]}' not in cmd:continue
     proc=AdoptedProcess(pid)
     if proc.poll() is not None:continue
     running[name]=(proc,[],(root/(name+'.adopted.log')).open('a'),kind,payload);todo.remove(item)
     atomic(root/(name+'.ADOPTED.json'),dict(pid=pid,utc=now(),reason='Gate B rule update; running simulations preserved'))
   while todo or running:
    for name,(proc,handles,log,kind,payload) in list(running.items()):
     if kind=='pair' and isinstance(proc,AdoptedProcess) and payload[0]!='B0':
      pairroot=W/'runs'/payload[0]/payload[1];legacy=read(pairroot/'RUNNER_GATE.json')
      if legacy and 'criterion' not in legacy:
       from runner_gate import evaluate
       updated=evaluate(*payload)
       atomic(root/(name+'.LEGACY_GATE_REVIEW.json'),dict(utc=now(),old_gate=legacy,new_gate=updated))
       if updated['status']!='PASS' and proc.poll() is None:
        atomic(root/(name+'.GATE_B_STOP.json'),dict(utc=now(),pids=stop_owned_pair(proc.pid),gate=updated,results_retained=True))
     if proc.poll() is not None:
      ok=proc.returncode==0
      if kind=='expert':ok=ok and read(W/'experts'/name/'VALIDATION_LATCH.json').get('status')=='PASS'
      if kind=='pair':
       ok=ok and read(W/'runs'/payload[0]/payload[1]/'COMPLETE.json').get('complete',False)
       gate=read(W/'runs'/payload[0]/payload[1]/'RUNNER_GATE.json')
       review=read(root/(name+'.LEGACY_GATE_REVIEW.json'))
       if gate.get('criterion') and gate.get('status')=='FAIL':ok=False
       if not ok and review.get('old_gate',{}).get('status')=='FAIL' and review.get('new_gate',{}).get('status')=='PASS':
        atomic(root/(name+'.GATE_RULE_RESUME.json'),dict(utc=now(),review=review,reuse_completed_scenes=True))
        todo.insert(0,(name,kind,payload))
        # Consume this one-time migration receipt, so genuine future failures do not retry forever.
        (root/(name+'.LEGACY_GATE_REVIEW.json')).rename(root/(name+'.LEGACY_GATE_REVIEW.consumed.json'))
        log.close()
        for x in handles:x.close()
        del running[name]
        continue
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
     if kind=='expert':cmd=[str(eae_launch.SIM),'-B','-u',str(H/'expert.py'),'--task',name];env=eae_launch.sim_environment(base,g)
     else:cmd=['/usr/bin/python3','-B','-u',str(H/'run_pair.py'),'--model',payload[0],'--task',payload[1],'--gpu',str(g)];env=base
     proc=subprocess.Popen(cmd,cwd=E,env=env,stdout=log,stderr=subprocess.STDOUT,stdin=subprocess.DEVNULL,pass_fds=fds)
     running[name]=(proc,handles,log,kind,payload);atomic(root/(name+'.STARTED.json'),dict(utc=now(),pid=proc.pid,gpu=g,host=socket.gethostname(),kind=kind))
     if not todo:break
    atomic(W/'STATUS.json',dict(utc=now(),host=socket.gethostname(),pid=os.getpid(),status='DRAINING_AFTER_FAILURE' if failed else 'RUNNING',stage='expert_validation' if stage==0 else 'model_closed_loop',running={n:p.pid for n,(p,_,_,_,_) in running.items()},pending=[x[0] for x in todo],failed=failed))
    if time.monotonic()>deadline and not running:failed.append('QUEUE_EXPIRED');break
    time.sleep(20)
   if failed:
    atomic(W/'STATUS.json',dict(utc=now(),status='STOPPED_GATE_OR_TECHNICAL_FAILURE',failed=failed,results_retained=True));return
  atomic(W/'STATUS.json',dict(utc=now(),status='COMPLETE'))
if __name__=='__main__':run()
