"""Wait for final H20 plain params, reuse existing verified relay, then promote atomically."""
from pathlib import Path
import datetime,fcntl,json,os,shlex,subprocess,time
E=Path(__file__).resolve().parents[2];H=Path(__file__).resolve().parent;CLI='/home/yandong.wang/.local/bin/fore-remote'
EXP='scaleup_20261104_plain_s42'
SRC=Path('/data/yandong.wang/workspace/fore/h20_shared_20261104/checkpoints/pi05_aloha_full_base')/EXP/'9000'
STAGE=H/'incoming/9000';DEST=E/'checkpoints/pi05_aloha_full_base'/EXP/'9000'
def now():return datetime.datetime.now(datetime.timezone.utc).isoformat()
def put(p,d):p.parent.mkdir(exist_ok=True,parents=True);q=p.with_name(p.name+'.partial');q.write_text(json.dumps(d,indent=2)+'\n');q.replace(p)
def remote(host,code,timeout=35):
 r=subprocess.run([CLI,host,'--purpose','status','--command',shlex.join(['python3','-c',code])],capture_output=True,text=True,timeout=timeout)
 if r.returncode:raise RuntimeError(r.stderr[-1000:])
 return json.loads(r.stdout)
def main():
 with (H/'watch.lock').open('a') as lock:
  fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
  if (H/'VERIFIED.json').exists() and (H/'EVAL_HANDOFF.json').exists():return
  while True:
   try:
    code='from pathlib import Path;import json;h=Path('+repr(str(E/'training/scaleup_20261104'))+');p=Path('+repr(str(SRC))+');d=json.loads((h/"runtime/arms/fm/CURRENT.json").read_text());print(json.dumps(dict(phase=d.get("phase"),ready=d.get("phase")=="ARM_COMPLETE" and (p/"params/_METADATA").is_file() and (p/"_CHECKPOINT_METADATA").is_file())))'
    status=remote('h20-3',code)
    if status['ready']:break
    put(H/'CURRENT.json',dict(status='WAIT_FINAL_PLAIN_CHECKPOINT',utc=now(),remote=status));time.sleep(60)
   except Exception as ex:put(H/'CURRENT.json',dict(status='WAIT_EXISTING_CONNECTION',utc=now(),error=repr(ex),new_login=False));time.sleep(60)
  # Run the existing SHA-verifying, staged relay on the workstation; exclude optimizer state.
  pc="from pathlib import Path\nimport datetime,json,subprocess,fcntl\nh=Path.home()/'workspace/fore/relay/plain_return_20261108';h.mkdir(exist_ok=True,parents=True)\nguard=(h/'copy.lock').open('a+')\ntry:fcntl.flock(guard,fcntl.LOCK_EX|fcntl.LOCK_NB)\nexcept BlockingIOError:raise SystemExit(0)\nprevious=h/'CURRENT.json'\nif previous.exists() and json.loads(previous.read_text()).get('status')=='COMPLETE':raise SystemExit(0)\ndef put(d):\n p=h/'CURRENT.json';q=h/'CURRENT.partial';q.write_text(json.dumps(d)+'\\n');q.replace(p)\ntry:\n put(dict(status='RUNNING',utc=datetime.datetime.now(datetime.timezone.utc).isoformat()))\n with (h/'relay.log').open('a') as log:\n  cmd=[str(Path.home()/'.local/bin/fore-run'),'--','python3',str(Path.home()/'workspace/fore/relay/relay_copy.py'),'h20-3:__SRC__','a100:__STAGE__','--batch-gb','0.5','--exclude','train_state/*']\n  r=subprocess.run(cmd,stdout=log,stderr=subprocess.STDOUT)\n put(dict(status='COMPLETE' if r.returncode==0 else 'FAILED',returncode=r.returncode,utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),source='__SRC__',stage='__STAGE__'))\nexcept Exception as ex:put(dict(status='FAILED',error=repr(ex)))\n"
  pc=pc.replace('__SRC__',str(SRC)).replace('__STAGE__',str(STAGE))
  launcher='from pathlib import Path;import subprocess,sys;h=Path.home()/"workspace/fore/relay/plain_return_20261108";h.mkdir(exist_ok=True,parents=True);p=h/"run.py";p.write_text('+repr(pc)+');q=subprocess.Popen(["python3","-B",str(p)],stdin=subprocess.DEVNULL,stdout=(h/"launch.log").open("a"),stderr=subprocess.STDOUT,start_new_session=True);print(__import__("json").dumps(dict(pid=q.pid)))'
  receipt=remote('workstation',launcher);put(H/'RELAY_STARTED.json',dict(utc=now(),**receipt))
  while True:
   try:
    state=remote('workstation','from pathlib import Path;import json;p=Path.home()/"workspace/fore/relay/plain_return_20261108/CURRENT.json";print(p.read_text() if p.exists() else "{}")')
    put(H/'CURRENT.json',dict(status='RELAY_'+state.get('status','STARTING'),utc=now(),remote=state))
    if state.get('status')=='FAILED':raise RuntimeError('Existing relay failed: '+str(state))
    if state.get('status')=='COMPLETE':break
   except Exception as ex:put(H/'CURRENT.json',dict(status='WAIT_EXISTING_CONNECTION_DURING_RELAY',utc=now(),error=repr(ex)))
   time.sleep(30)
  assert (STAGE/'params/_METADATA').is_file() and (STAGE/'_CHECKPOINT_METADATA').is_file() and (STAGE/'assets').is_dir()
  assert not any(p.is_symlink() for p in STAGE.rglob('*'))
  if DEST.exists():raise FileExistsError('Retain existing destination, no overwrite: '+str(DEST))
  DEST.parent.mkdir(exist_ok=True,parents=True);STAGE.rename(DEST)
  put(H/'VERIFIED.json',dict(status='PARAMS_ASSETS_PROMOTED',utc=now(),source=str(SRC),checkpoint=str(DEST),verification='Existing relay_copy per-file source/destination SHA; optimizer excluded; atomic final directory promotion',relay=state))
  # Restart only our CPU held8 controller on A100-1 so the newly available model is detected.
  # Its durable GPU workers and CF collection are retained.
  code="from pathlib import Path\nimport os,signal,subprocess,time,json\np=Path('__CONTROLLER__')\nfor q in Path('/proc').iterdir():\n if not q.name.isdigit():continue\n try:\n  if q.stat().st_uid!=os.getuid():continue\n  a=(q/'cmdline').read_bytes().decode().split('\\0')\n  if str(p) not in a or not any(x in a for x in ['--run','--supervise']):continue\n  env=(q/'environ').read_bytes().decode().split('\\0');cohort=next((v.split('=',1)[1] for v in env if v.startswith('FORE_E0_COHORT=')),'held8')\n  if cohort=='held8':os.kill(int(q.name),signal.SIGTERM)\n except (OSError,UnicodeError):pass\ntime.sleep(2)\nwith (p.parents[2]/'transfers/plain_return_20261108/held8_restart.log').open('a') as log:\n c=subprocess.Popen(['python3','-B','-u',str(p),'--supervise'],env=dict(os.environ,FORE_E0_COHORT='held8'),stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)\nprint(json.dumps(dict(pid=c.pid,priority='held8 two noise replicates first')))\n"
  launch=remote('a100-1',code.replace('__CONTROLLER__',str(E/'eval/unseen_e0_20261106/controller.py')))
  put(H/'EVAL_HANDOFF.json',dict(status='HELD8_CONTROLLER_STARTED',utc=now(),**launch))
def supervise():
 with (H/'supervisor.lock').open('a+') as guard:
  fcntl.flock(guard,fcntl.LOCK_EX|fcntl.LOCK_NB)
  for attempt in range(3):
   with (H/('worker_'+str(attempt)+'.log')).open('a') as log:p=subprocess.Popen(['python3','-B','-u',str(Path(__file__))],stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
   born=time.time()
   while p.poll() is None:
    hb=H/'CURRENT.json';stamp=hb.stat().st_mtime if hb.exists() else born
    if time.time()-max(born,stamp)>1200:
     p.terminate();p.wait(timeout=15);break
    put(H/'SUPERVISOR.json',dict(status='WATCHING',utc=now(),worker_pid=p.pid,attempt=attempt));time.sleep(20)
   if p.returncode==0:return
  put(H/'NEEDS_ATTENTION.json',dict(utc=now(),status='FAILED_AFTER_3_ATTEMPTS',logs_preserved=True))
if __name__=='__main__':
 import sys
 supervise() if '--supervise' in sys.argv else main()
