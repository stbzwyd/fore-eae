"""Finite supervisor; adopts the live owned trainer, no process-name killing."""
import pathlib,json,subprocess,time,fcntl,datetime,os
H=pathlib.Path(__file__).resolve().parent;W=H/'runtime';W.mkdir(exist_ok=True,parents=True)
def read(p):return json.loads(p.read_text()) if p.exists() else {}
def alive(pid):
 try:
  p=pathlib.Path('/proc',str(pid));return p.joinpath('stat').read_text().rsplit(')',1)[1].split()[0]!='Z' and str(H/'launch.py').encode() in p.joinpath('cmdline').read_bytes()
 except OSError:return False
with (W/'supervisor.lock').open('a') as guard:
 fcntl.flock(guard,fcntl.LOCK_EX|fcntl.LOCK_NB)
 failures=0;seen_exits=set()
 for _ in range(7*24*60*3):
  current=read(W/'CURRENT.json');pid=current.get('pid') or read(W/'STARTED.json').get('pid');exitv=read(W/'EXIT.json')
  if exitv.get('returncode')==0:break
  if alive(pid):
   (W/'SUPERVISOR.json').write_text(json.dumps(dict(status='ADOPTED_RUNNING',pid=pid,utc=datetime.datetime.now(datetime.timezone.utc).isoformat()))+'\n');time.sleep(20);continue
  if list(W.glob('NONFINITE*')) or failures>=3:
   (W/'NEEDS_ATTENTION.json').write_text(json.dumps(dict(status='STOPPED_FINITE_RESTART_LIMIT_OR_NONFINITE',failures=failures))+'\n');break
  if exitv:
   key=json.dumps(exitv,sort_keys=True)
   if key not in seen_exits:failures+=1;seen_exits.add(key)
   if failures>=3:
    (W/'NEEDS_ATTENTION.json').write_text(json.dumps(dict(status='STOPPED_THREE_DISTINCT_FAILURES',last_exit=exitv))+'\n');break
   (W/f'EXIT_ENVIRONMENT_ATTEMPT_{failures}.json').write_text(json.dumps(exitv)+'\n');(W/'EXIT.json').unlink()
  with (W/f'controller_restart_{failures}.log').open('ab') as log:
   child=subprocess.Popen(['/usr/bin/python3','-B','-u',str(H/'run.py')],stdout=log,stderr=subprocess.STDOUT,stdin=subprocess.DEVNULL,start_new_session=True)
  time.sleep(10)
  # Another live controller's inherited owner lock is an ordinary wait.
  if child.poll() is not None and not alive(read(W/'CURRENT.json').get('pid')):failures+=1
  time.sleep(20)
