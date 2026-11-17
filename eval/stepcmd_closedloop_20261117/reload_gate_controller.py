"""Replace only CPU controller; existing pair/simulator/server processes survive."""
from closed_common import *
import signal,time,subprocess,socket
status=read(W/'STATUS.json');pid=status['pid']
assert status['host']==socket.gethostname() and status['stage']=='model_closed_loop'
cmd=Path(f'/proc/{pid}/cmdline').read_bytes().split(b'\0')
assert str(H/'controller.py').encode() in cmd
atomic(W/'GATE_B_CONTROLLER_BEFORE.json',status)
os.kill(pid,signal.SIGTERM)
for _ in range(50):
 try:state=Path(f'/proc/{pid}/stat').read_text().rsplit(')',1)[1].split()[0]
 except FileNotFoundError:break
 if state=='Z':break
 time.sleep(.1)
else:raise RuntimeError('Old controller did not exit')
subprocess.run(['/usr/bin/python3',str(H/'start.py')],check=True)
