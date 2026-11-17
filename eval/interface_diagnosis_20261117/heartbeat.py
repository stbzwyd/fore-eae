from diag_common import *
import time,fcntl,os

def alive(pid,needle):
 try:return needle in Path('/proc',str(pid),'cmdline').read_bytes().decode()
 except OSError:return False
with (W/'heartbeat.lock').open('a') as lock:
 fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
 for _ in range(2880):
  try:
   p=read(W/'STATUS.json');s=read(W/'SMOKE_STATUS.json') if (W/'SMOKE_STATUS.json').exists() else {}
   atomic(W/'HEARTBEAT.json',dict(utc=now(),pipeline=p,pipeline_alive=alive(p.get('pid'),str(H/'run_pipeline.py')),child_alive=alive(p.get('child_pid'),str(H)),smoke=s,smoke_alive=s.get('status')=='RUNNING' and alive(s.get('pid'),str(H/'extract.py'))))
   if p.get('status') in ['COMPLETE','FAILED_NEEDS_REPAIR','WAIT_EXPIRED'] and s.get('status')!='RUNNING':break
  except (OSError,ValueError):pass
  time.sleep(30)
