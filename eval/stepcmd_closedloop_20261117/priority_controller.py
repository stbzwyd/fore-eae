"""Authorized finite sequence: replan validation -> CF steps -> reorder -> B0 -> taskcmd tail."""
from controller import *
REORDER=E/'validation/reorder_closedloop_20261117'

def count(model,task,condition):
 return len(list((W/'runs'/model/task/condition/'episodes'/task).glob('episode*/result.json')))

def run_priority():
 root=W/'nodes'/socket.gethostname();root.mkdir(parents=True,exist_ok=True)
 with (W/'controller.lock').open('a') as lock:
  fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
  adopted={}
  for f in root.glob('*.STARTED.json'):
   r=read(f);pid=r.get('pid')
   if not pid:continue
   try:cmd=Path(f'/proc/{pid}/cmdline').read_bytes().replace(b'\0',b' ').decode()
   except FileNotFoundError:continue
   if str(H/'run_pair.py') not in cmd:continue
   name=f.name.removesuffix('.STARTED.json')
   if '__' not in name:continue
   model,task=name.split('__',1);proc=AdoptedProcess(pid)
   if proc.poll() is None:adopted[name]=(proc,[],(root/(name+'.replan_adopt.log')).open('a'),'adopt',(model,task))
  stages=[('replan_validation',[(t,'expert',(None,t)) for t in TASKS]),
   ('primary_stepcmd',[(m+'__'+t,'primary',(m,t)) for t in TASKS for m in ['expanded_plain','expanded_bn']]),
   ('b0_stepcmd',[('B0__'+t,'b0_step',('B0',t)) for t in TASKS]),
   ('taskcmd_tail',[(m+'__'+t,'taskcmd_tail',(m,t)) for t in TASKS for m in MODELS])]
  for stage,jobs in stages:
   if stage=='b0_stepcmd':
    atomic(W/'PRIMARY_STEPCMD_COMPLETE.json',dict(utc=now(),complete=True,expected=500))
    while read(REORDER/'STATUS.json').get('status')!='COMPLETE':
     other=read(REORDER/'STATUS.json')
     if other.get('status','').startswith('STOPPED'):
      atomic(W/'STATUS.json',dict(utc=now(),pid=os.getpid(),host=socket.gethostname(),status='BLOCKED_REORDER_FAILURE',reorder=other));return
     atomic(W/'STATUS.json',dict(utc=now(),pid=os.getpid(),host=socket.gethostname(),status='WAIT_REORDER',running={},pending=[x[0] for x in jobs],failed=[]));time.sleep(30)
   todo=[]
   for name,kind,(model,task) in jobs:
    receipt=read(W/'experts'/task/'VALIDATION_REPLAN10.json') if kind=='expert' else read(W/'runs'/model/task/(kind.upper()+'_COMPLETE.json'))
    if not (receipt.get('status')=='PASS' if kind=='expert' else receipt.get('complete')):todo.append((name,kind,(model,task)))
   running=adopted if stage=='replan_validation' else {};failed=[]
   while todo or running:
    for name,(proc,handles,log,kind,payload) in list(running.items()):
     model,task=payload
     if kind=='adopt' and count(model,task,'taskcmd')>=20 and proc.poll() is None:
      pids=stop_owned_pair(proc.pid)
      atomic(root/(name+'.TASKCMD_PREFIX_PAUSED.json'),dict(utc=now(),pids=pids,completed=count(model,task,'taskcmd'),reason='User reprioritized after first20; results and partial episode retained',not_failure=True))
     if proc.poll() is not None:
      if kind=='adopt':ok=count(model,task,'taskcmd')>=20
      elif kind=='expert':ok=proc.returncode==0 and read(W/'experts'/task/'VALIDATION_REPLAN10.json').get('status')=='PASS'
      else:ok=proc.returncode==0 and read(W/'runs'/model/task/(kind.upper()+'_COMPLETE.json')).get('complete',False)
      if not ok:failed.append(name)
      atomic(root/(name+'.'+kind+'.EXIT.json'),dict(utc=now(),returncode=proc.returncode,accepted=ok))
      log.close()
      for x in handles:x.close()
      del running[name]
    if failed:todo=[]
    for gpu in pool.c.gpu_snapshot()['idle_gpu_indices'] if todo and pool.admission.allow_new_work() else []:
     try:handles=pool.gpu_locks(gpu)
     except BlockingIOError:continue
     name,kind,(model,task)=todo.pop(0);fds=tuple(x.fileno() for x in handles)
     base=dict(eae_launch.clean_environment(),CRAFT_LOCK_FDS=','.join(map(str,fds)))
     if kind=='expert':cmd=[str(eae_launch.SIM),'-B','-u',str(H/'expert_replan.py'),'--task',task,'--limit','10'];env=eae_launch.sim_environment(base,gpu)
     else:cmd=['/usr/bin/python3','-B','-u',str(H/'run_pair.py'),'--model',model,'--task',task,'--gpu',str(gpu),'--phase',kind];env=base
     log=(root/(name+'.'+kind+f'.{time.time_ns()}.log')).open('w')
     proc=subprocess.Popen(cmd,cwd=E,env=env,stdout=log,stderr=subprocess.STDOUT,stdin=subprocess.DEVNULL,pass_fds=fds)
     running[name]=(proc,handles,log,kind,(model,task))
     atomic(root/(name+'.'+kind+'.STARTED.json'),dict(utc=now(),pid=proc.pid,gpu=gpu,host=socket.gethostname(),kind=kind))
     if not todo:break
    atomic(W/'STATUS.json',dict(utc=now(),host=socket.gethostname(),pid=os.getpid(),status='DRAINING_AFTER_FAILURE' if failed else 'RUNNING',stage=stage,running={k:v[0].pid for k,v in running.items()},pending=[x[0] for x in todo],failed=failed))
    time.sleep(5)
   if failed:
    atomic(W/'STATUS.json',dict(utc=now(),pid=os.getpid(),host=socket.gethostname(),status='STOPPED_GATE_OR_TECHNICAL_FAILURE',failed=failed));return
  atomic(W/'STATUS.json',dict(utc=now(),status='COMPLETE'))
if __name__=='__main__':run_priority()
