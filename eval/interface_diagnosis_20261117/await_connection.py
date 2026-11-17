"""Finite attempts to use existing authenticated channels, never request login."""
from diag_common import *
import subprocess,time,fcntl,os
with (W/'connection_wait.lock').open('a') as lock:
 fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
 for attempt in range(144):
  errors=[]
  for host in ['a100-2','a100-1']:
   cmd=['/home/yandong.wang/.local/bin/fore-remote',host,'--purpose','deploy','--command',f'/usr/bin/python3 -B {H}/start.py']
   try:
    r=subprocess.run(cmd,stdin=subprocess.DEVNULL,capture_output=True,text=True,timeout=45)
    if r.returncode==0 and ('STARTED' in r.stdout or 'ALREADY_ACTIVE' in r.stdout):
     atomic(W/'CONNECTION_WAIT.json',dict(status='DELIVERED',host=host,utc=now(),output=r.stdout));raise SystemExit(0)
    errors.append(dict(host=host,error=(r.stderr+r.stdout)[-1000:]))
   except subprocess.TimeoutExpired:errors.append(dict(host=host,error='Existing channel timed out'))
  atomic(W/'CONNECTION_WAIT.json',dict(status='WAIT_EXISTING_CONNECTION',attempt=attempt,utc=now(),pid=os.getpid(),errors=errors,no_authentication=True))
  time.sleep(600)
 atomic(W/'CONNECTION_WAIT.json',dict(status='WAIT_EXPIRED',utc=now()))
