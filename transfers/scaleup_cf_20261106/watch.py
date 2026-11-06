"""Adopt the direct dataset sender; recover dead/stale CPU transport at most3times."""
from pathlib import Path
import fcntl,json,os,signal,subprocess,time,datetime
H=Path(__file__).resolve().parent

def read(p):return json.loads(p.read_text()) if p.exists() else {}
def put(p,v):
 t=p.with_name(p.name+'.tmp');t.write_text(json.dumps(v,indent=2)+'\n');t.replace(p)
def alive(pid):
 try:return str(H/'send.py').encode() in Path('/proc',str(pid),'cmdline').read_bytes().split(b'\0') and Path('/proc',str(pid),'stat').read_text().rsplit(')',1)[1].split()[0]!='Z'
 except OSError:return False
with (H/'watch.lock').open('a') as lock:
 fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB);pid=read(H/'HF_QUOTA_FALLBACK.json').get('pid');count=0
 while not (H/'READY.json').exists():
  if not alive(pid):
   if count>=3:
    put(H/'WATCH_FAILED.json',dict(utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),reason='3 CPU transport recoveries exhausted; verified chunks retained'));break
   if (H/'FAILED.json').exists():(H/'FAILED.json').rename(H/f'FAILED_before_recovery_{time.time_ns()}.json')
   with (H/'watch_sender.log').open('ab') as log:p=subprocess.Popen(['/usr/bin/python3','-B','-u',str(H/'send.py')],stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
   pid=p.pid;count+=1
  value=read(H/'CURRENT.json')
  if value.get('utc') and time.time()-datetime.datetime.fromisoformat(value['utc']).timestamp()>1200 and alive(pid):os.kill(pid,signal.SIGTERM)
  put(H/'WATCH.json',dict(utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),pid=os.getpid(),sender_pid=pid,recovery_count=count,verified_chunks_retained=True));time.sleep(30)
