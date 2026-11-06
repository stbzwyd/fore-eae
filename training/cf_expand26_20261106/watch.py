"""Adopt the node and recover a dead CPU controller without killing collectors."""
from pathlib import Path
import argparse,datetime,fcntl,json,os,socket,subprocess,time
H=Path(__file__).resolve().parent;E=H.parents[1];W=E/'validation/cf_expand26_20261106';R=W/'runtime'/socket.gethostname();R.mkdir(exist_ok=True,parents=True)
def read(p):
 try:return json.loads(p.read_text())
 except (OSError,ValueError):return {}
def alive(pid):
 try:return (str(H/'node.py').encode() in Path('/proc',str(pid),'cmdline').read_bytes().split(b'\0') and Path('/proc',str(pid),'stat').read_text().rsplit(')',1)[1].split()[0]!='Z')
 except OSError:return False
p=argparse.ArgumentParser();p.add_argument('--gpus',required=True);a=p.parse_args()
with (R/'watch.lock').open('a') as guard:
 fcntl.flock(guard,fcntl.LOCK_EX|fcntl.LOCK_NB);pid=read(R/'NODE.json').get('pid');failures=0
 for _ in range(14*24*60*2):
  if (W/'PACK_READY.json').exists() or (W/'PACK_FAILURE.json').exists() or (R/'NEEDS_ATTENTION.json').exists():break
  if not alive(pid):
   if failures>=3:
    (R/'WATCH_STOPPED.json').write_text(json.dumps(dict(reason='Three CPU controller recovery attempts exhausted'))+'\n');break
   with (R/'controller.log').open('ab') as log:q=subprocess.Popen(['/data/yandong.wang/workspace/shared/envs/openpi-fore-v2/bin/python','-B','-u',str(H/'node.py'),'--gpus',a.gpus],stdout=log,stderr=subprocess.STDOUT,stdin=subprocess.DEVNULL,start_new_session=True)
   pid=q.pid;failures+=1;(R/'NODE.json').write_text(json.dumps(dict(pid=pid,gpus=a.gpus,utc=datetime.datetime.now(datetime.timezone.utc).isoformat()))+'\n')
  (R/'WATCH.json').write_text(json.dumps(dict(node_pid=pid,recovery_count=failures,utc=datetime.datetime.now(datetime.timezone.utc).isoformat()))+'\n');time.sleep(30)
