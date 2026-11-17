from reorder_common import *
import signal,time,subprocess
s=read(W/'STATUS.json');pid=s.get('pid')
if s.get('status') not in ['WAIT_PRIOR_1500','WAIT_PRIMARY_STEPCMD']:raise SystemExit('Not a CPU-only waiter; no reload')
try:args=(Path('/proc')/str(pid)/'cmdline').read_bytes().split(b'\0')
except FileNotFoundError:args=[]
if str(H/'controller.py').encode() in args:
 os.kill(pid,signal.SIGTERM)
 for _ in range(20):
  if not (Path('/proc')/str(pid)).exists():break
  time.sleep(.2)
subprocess.run(['/usr/bin/python3','-B',str(H/'start.py')],check=True)
