from closed_common import *
import fcntl,socket,subprocess
root=W/'nodes'/socket.gethostname();root.mkdir(parents=True,exist_ok=True)
with (root/'pilot.lock').open('a') as lock:
 try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
 except BlockingIOError:print('ALREADY_ACTIVE');raise SystemExit
 with (root/'pilot_node.log').open('a') as log:
  p=subprocess.Popen(['/usr/bin/python3','-B',str(H/'pilot_node.py')],cwd=E,stdout=log,stderr=subprocess.STDOUT,stdin=subprocess.DEVNULL,start_new_session=True)
 print('PILOT_STARTED',p.pid)
