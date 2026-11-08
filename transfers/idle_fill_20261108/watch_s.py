"""Finite recovery of the approved S parameter copy; reuse existing authenticated pipe only."""
from pathlib import Path
import datetime,fcntl,json,shlex,subprocess,time
H=Path(__file__).resolve().parent;E=H.parents[1];CLI='/home/yandong.wang/.local/bin/fore-remote'
def put(d):
 p=H/'S_CURRENT.json';t=p.with_suffix('.partial');t.write_text(json.dumps(d,indent=2)+'\n');t.replace(p)
def rpc(code):
 r=subprocess.run([CLI,'workstation','--purpose','status','--command',shlex.join(['python3','-c',code])],capture_output=True,text=True,timeout=35)
 if r.returncode:raise RuntimeError(r.stderr[-1200:])
 return json.loads(r.stdout)
def main():
 with (H/'s_watch.lock').open('a+') as lock:
  fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB);retries=0
  while True:
   try:
    d=rpc('from pathlib import Path;import json,os;h=Path.home()/"workspace/fore/relay/idle_fill_s_20261108";p=h/"CURRENT.json";d=json.loads(p.read_text()) if p.exists() else {};d["live_pids"]=[]\nfor q in Path("/proc").iterdir():\n if not q.name.isdigit():continue\n try:\n  if q.stat().st_uid==os.getuid() and str(h/"run.py") in (q/"cmdline").read_bytes().decode().split("\\0"):d["live_pids"].append(int(q.name))\n except (OSError,UnicodeError):pass\nprint(json.dumps(d))')
    put(dict(utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),remote=d,retries=retries,new_login=False))
    if d.get('status')=='EVAL_STARTED':return
    if not d.get('live_pids'):
     if retries>=3:raise RuntimeError('Copy recovery exhausted; logs retained')
     retries+=1
     rpc('from pathlib import Path;import subprocess,json;h=Path.home()/"workspace/fore/relay/idle_fill_s_20261108";p=subprocess.Popen(["python3","-B","-u",str(h/"run.py")],stdin=subprocess.DEVNULL,stdout=(h/"launch.log").open("a"),stderr=subprocess.STDOUT,start_new_session=True);print(json.dumps(dict(pid=p.pid)))')
   except Exception as ex:
    put(dict(status='NEEDS_ATTENTION' if retries>=3 else 'WAIT_EXISTING_PIPE',utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),error=repr(ex),retries=retries,new_login=False))
    if retries>=3:return
   time.sleep(60)
if __name__=='__main__':main()
