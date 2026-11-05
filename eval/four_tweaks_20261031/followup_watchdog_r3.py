"""Finite death-only supervision; stale hearts alarm without killing live work."""
import fcntl,os,subprocess,sys,time,traceback
from followup_core import *
sys.path.insert(0,str(E/'eval'))
from g4_keeper import identity,same_process

def find(script):
 found=[]
 for p in Path('/proc').glob('[0-9]*'):
  v=identity(int(p.name))
  if v and v['uid']==os.getuid() and v['state'] not in ('Z','X') and str(script) in v['argv']:found.append(v)
 if len(found)>1:raise RuntimeError('Multiple exact owned services '+str(script))
 return found[0] if found else None

def pending_evals():
 state=read(Q/'runtime/state.json').get('jobs',{})
 return any(not j.get('smoke') and not j.get('queue_disabled') and state.get(j['name'],{}).get('status') not in ('COMPLETE','FAILED') for j in registry()['jobs'])

def main():
 if read(HERE/'CANCEL_NEW_JOBS.json').get('new_gpu_work_allowed') is False:return
 R.mkdir(parents=True,exist_ok=True)
 with (R/'watchdog.lock').open('a') as guard:
  fcntl.flock(guard,fcntl.LOCK_EX|fcntl.LOCK_NB);start=once(R/'WATCHDOG_START.json',dict(epoch=time.time(),utc=now(),deadline_epoch=time.time()+14*86400));status=read(R/'watchdog.json');counts=status.get('restarts',{});seen=status.get('seen',{})
  if status.get('generation')!=3:seen['coordinator']=False
  while time.time()<start['deadline_epoch']:
   if read(HERE/'CANCEL_NEW_JOBS.json').get('new_gpu_work_allowed') is False:return
   try:
    finished=read(R/'state.json').get('phase')=='COMPLETE';pending=pending_evals();processes={}
    roles=[('coordinator','/usr/bin/python3',HERE/'followup_coordinator_r3.py',R/'state.json',not finished,[]),
           ('report',PY,HERE/'report_pipeline.py',REPORTS/'heartbeat.json',not(finished and not pending),[]),
           ('admission','/usr/bin/python3',HERE/'admit_interp.py',E/'validation/four_tweaks_20261031/admission/heartbeat.json',not (E/'validation/four_tweaks_20261031/admission/ADMITTED.json').exists(),[]),
           ('aggregate',PY,HERE/'aggregate_followup.py',R/'aggregate/heartbeat.json',not (R/'aggregate/COMPLETE.json').exists(),[]),
           ('rest800',PY,HERE/'report_rest480.py',E/'validation/four_tweaks_20261031/rest480/heartbeat.json',not (E/'validation/four_tweaks_20261031/rest480/FM42_800.json').exists(),[]),
           ('controller','/usr/bin/python3',Q/'controller_r4.py',Q/'runtime/state.json',pending,['--run'])]
    for role,py,script,heart,needed,args in roles:
     live=find(script)
     if needed and live is None:
      natural=(role=='controller' and read(Q/'runtime/state.json').get('phase') in ('COMPLETE','COMPLETE_WITH_FAILURES'))
      if seen.get(role) and not natural:counts[role]=counts.get(role,0)+1
      if counts.get(role,0)>3:
       once(R/'alerts'/(role+'_restart_limit.json'),dict(status='RESTART_LIMIT',utc=now(),role=role,restarts=counts[role]));continue
      log=R/'logs'/(role+'_'+str(time.time_ns())+'.log');log.parent.mkdir(parents=True,exist_ok=True)
      env=dict(os.environ,CUDA_VISIBLE_DEVICES='',JAX_PLATFORMS='cpu') if role in ('report','aggregate','rest800') else dict(os.environ)
      command=[py,'-B','-u',str(script),*args]
      with log.open('x') as f:child=subprocess.Popen(command,cwd=E,env=env,stdin=subprocess.DEVNULL,stdout=f,stderr=subprocess.STDOUT,start_new_session=True)
      live=identity(child.pid);once(R/'spawns'/(role+'_'+str(time.time_ns())+'.json'),dict(utc=now(),role=role,command=command,child=live,natural_revision_wakeup=natural,log=str(log)))
     if live:
      seen[role]=True
      if heart.exists() and time.time()-heart.stat().st_mtime>1200:
       key=role+'_stale_'+str(int(heart.stat().st_mtime));path=R/'alerts'/(key+'.json')
       if not path.exists():
        once(path,dict(status='STALE_HEARTBEAT_ALARM_ONLY',utc=now(),role=role,child=live,heartbeat=str(heart),age=time.time()-heart.stat().st_mtime,no_signal_sent=True))
        from followup_coordinator_r3 import emit
        emit(key,f'{role} heartbeat older than20min while exact born process remains alive; alarm only, not killed. {path}','MONITOR_ALERT')
     processes[role]=live
    atomic(R/'watchdog.json',dict(status='RUNNING',generation=3,utc=now(),pid=os.getpid(),processes=processes,restarts=counts,seen=seen,deadline_epoch=start['deadline_epoch']))
    if finished and not pending and (E/'validation/four_tweaks_20261031/rest480/FM42_800.json').exists():
     once(R/'WATCHDOG_COMPLETE.json',dict(status='COMPLETE',utc=now(),restarts=counts));return
   except Exception:atomic(R/'watchdog_error.json',dict(utc=now(),error=traceback.format_exc()))
   time.sleep(20)
  once(R/'WATCHDOG_TIMEOUT.json',dict(status='TIMEOUT_14D',utc=now(),active_processes_not_killed=True))
if __name__=='__main__':main()
