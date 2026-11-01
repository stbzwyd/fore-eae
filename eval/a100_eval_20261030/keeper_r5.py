"""Finite CPU guardian: adopt the existing evaluation controller; manage final reporter."""
import fcntl,os,subprocess,sys,time
from pathlib import Path
import controller_r4 as r
HERE=r.HERE;WORK=r.WORK;ROOT=r.ROOT
def find(script,flag=None):
 for p in Path('/proc').glob('[0-9]*'):
  v=r.ident(int(p.name))
  if not v or v['uid']!=os.getuid() or v['state']=='Z':continue
  if str(script) in v['argv'] and (flag is None or flag in v['argv']):return v
 return None
def main():
 with (WORK/'keeper_r5.lock').open('a') as guard:
  fcntl.flock(guard,fcntl.LOCK_EX|fcntl.LOCK_NB);deadline=time.monotonic()+72*3600;restarts={'controller':0,'reporter':0};children={}
  while time.monotonic()<deadline:
   state=r.read(WORK/'state.json');done=state.get('phase') in ['COMPLETE','COMPLETE_WITH_FAILURES','SMOKE_TECHNICAL_FAILURE'];processes={}
   for role,script,flag,needed in [('controller',HERE/'controller_r4.py','--run',not done),('reporter',HERE/'reporter_r2.py',None,not (WORK/'reporting/COMPLETE.json').exists())]:
    live=find(script,flag)
    if needed and live is None:
     if role in children:restarts[role]+=1
     if restarts[role]>3:r.atomic(WORK/'keeper_r5.json',dict(status='FAILED_RESTART_LIMIT',role=role,utc=r.now()));return 4
     cmd=[sys.executable,'-B','-u',str(script)]+([flag] if flag else [])
     with (WORK/(role+'_r5_'+str(time.time_ns())+'.log')).open('x') as out:children[role]=subprocess.Popen(cmd,cwd=ROOT,env=dict(os.environ,CUDA_VISIBLE_DEVICES='',JAX_PLATFORMS='cpu') if role=='reporter' else os.environ,stdin=subprocess.DEVNULL,stdout=out,stderr=subprocess.STDOUT,start_new_session=True)
     live=r.ident(children[role].pid)
    processes[role]=live
   r.atomic(WORK/'keeper_r5.json',dict(status='RUNNING',pid=os.getpid(),utc=r.now(),processes=processes,restarts=restarts))
   if done and (WORK/'reporting/COMPLETE.json').exists():return 0
   time.sleep(10)
  return 5
if __name__=='__main__':raise SystemExit(main())
