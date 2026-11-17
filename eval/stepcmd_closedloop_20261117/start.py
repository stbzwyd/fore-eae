from closed_common import *
import subprocess,fcntl
W.mkdir(parents=True,exist_ok=True)
if (W/'STOP_REQUEST.json').exists():print('STOPPED_BY_EXPERT_GATE');raise SystemExit
with (W/'controller.lock').open('a') as lock:
 try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
 except BlockingIOError:print('ALREADY_RUNNING');raise SystemExit
 with (W/'controller.log').open('a') as log:
  p=subprocess.Popen(['/usr/bin/python3','-B','-u',str(H/'priority_controller.py')],cwd=E,stdout=log,stderr=subprocess.STDOUT,stdin=subprocess.DEVNULL,start_new_session=True)
 print('CONTROLLER_STARTED',p.pid)
