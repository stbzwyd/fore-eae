from reorder_common import *
import signal,time,socket
s=read(W/'STATUS.json');assert s['host']==socket.gethostname()
pid=s['pid'];args=Path(f'/proc/{pid}/cmdline').read_bytes().split(b'\0');assert str(H/'controller.py').encode() in args
atomic(W/'STOP_REQUEST.json',dict(utc=now(),reason='Contact Entity/Component bug repair; retain all results',status_before=s))
os.kill(pid,signal.SIGTERM)
stopped=[]
def children(parent):
 try:ids=Path(f'/proc/{parent}/task/{parent}/children').read_text().split()
 except FileNotFoundError:return []
 result=[]
 for x in ids:result+=children(int(x))+[int(x)]
 return result
for name,pid in s.get('running',{}).items():
 try:cmd=Path(f'/proc/{pid}/cmdline').read_bytes().split(b'\0')
 except FileNotFoundError:continue
 assert any(str(H/f).encode() in cmd for f in ['run_pair.py','experts.py'])
 for child in children(pid)+[pid]:
  try:os.kill(child,signal.SIGTERM);stopped.append(child)
  except ProcessLookupError:pass
atomic(W/'STATUS.json',dict(utc=now(),status='PAUSED_CONTACT_BUG_REPAIR',host=socket.gethostname(),stopped=stopped,results_retained=True))
print('PAUSED',len(stopped))
