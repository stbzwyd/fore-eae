from diag_common import *
import fcntl,subprocess,sys,os
# No process is killed or displaced. The pipeline checks all existing GPU leases.
with (W/'pipeline.lock').open('a') as lock:
 try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
 except BlockingIOError:print('ALREADY_ACTIVE');raise SystemExit(0)
 with (W/'pipeline.log').open('a') as log:
  p=subprocess.Popen(['/usr/bin/python3','-B',str(H/'run_pipeline.py')],stdout=log,stderr=subprocess.STDOUT,stdin=subprocess.DEVNULL,start_new_session=True)
 atomic(W/'STARTED.json',dict(utc=now(),pid=p.pid,training=False));print('STARTED',p.pid)
