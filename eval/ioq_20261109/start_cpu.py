"""Start only idempotent CPU supervisors over existing authenticated connections."""
from pathlib import Path
import datetime,json,shlex,subprocess,os
E=Path(__file__).resolve().parents[2];H=Path(__file__).resolve().parent;W=E/'validation/ioq_20261109'
PROGRAM='''import fcntl,json,os,subprocess
from pathlib import Path
E=Path(ROOT);host=HOST
N=E/'validation/ioq_20261109/nodes'/host;N.mkdir(parents=True,exist_ok=True)
lock=(N/'supervisor.lock').open('a')
try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
except BlockingIOError:print(json.dumps(dict(host=host,status='EXISTING_SUPERVISOR')));raise SystemExit(0)
lock.close()
with (N/'startup.log').open('a') as out:
 p=subprocess.Popen(['/usr/bin/python3','-B','-u',str(E/'eval/ioq_20261109/controller.py'),'--supervise'],stdin=subprocess.DEVNULL,stdout=out,stderr=subprocess.STDOUT,start_new_session=True)
print(json.dumps(dict(host=host,status='CPU_SUPERVISOR_STARTED',pid=p.pid,gpu_started_by_this_command=False)))
'''
def main():
 results=[]
 for host in ('a100-1','a100-2','a100-3'):
  code=PROGRAM.replace('ROOT',repr(str(E))).replace('HOST',repr(host))
  if host=='a100-3':cmd=['/usr/bin/python3','-c',code]
  else:cmd=['/home/yandong.wang/.local/bin/fore-remote',host,'--purpose','deploy','--command',shlex.join(['/usr/bin/python3','-c',code])]
  try:
   r=subprocess.run(cmd,capture_output=True,text=True,timeout=50)
   if r.returncode:raise RuntimeError(r.stderr[-1500:] or r.stdout[-1500:])
   results.append(json.loads(r.stdout))
  except Exception as ex:results.append(dict(host=host,status='CPU_START_FAILED' if host=='a100-3' else 'WAIT_EXISTING_CONNECTION',error=str(ex),new_authentication=False))
 receipt=dict(utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),nodes=results)
 (W/'STARTUP_RECEIPT.json').write_text(json.dumps(receipt,indent=2)+'\n');print(json.dumps(receipt))
if __name__=='__main__':main()
