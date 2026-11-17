from closed_common import *
import subprocess,time,fcntl
with (W/'reporter.lock').open('a') as lock:
 fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
 for _ in range(864):
  for script in [H/'report.py',E/'eval/reorder_closedloop_20261117/report.py']:
   with (W/'reporter.log').open('a') as log:subprocess.run(['/usr/bin/python3','-B',str(script)],stdout=log,stderr=subprocess.STDOUT,timeout=120)
  if read(W/'STATUS.json').get('status')=='COMPLETE' and read(E/'validation/reorder_closedloop_20261117/STATUS.json').get('status')=='COMPLETE':break
  time.sleep(300)
