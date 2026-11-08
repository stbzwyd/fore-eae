"""Adopt a live physical copy; retry at most3 failed input deployments."""
from pathlib import Path
import datetime,fcntl,json,os,subprocess,time
H=Path(__file__).resolve().parent;W=Path('/data/yandong.wang/workspace/fore/h20_shared_20261104/validation/scaleup_recovery_20261108');script=str(H/'prepare_h20_inputs_20261108.py')
def workers():
 rows=[]
 for p in Path('/proc').iterdir():
  if not p.name.isdigit():continue
  try:a=p.joinpath('cmdline').read_bytes().decode().split('\0')[:-1]
  except (OSError,UnicodeDecodeError):continue
  if script in a:rows.append(int(p.name))
 return rows
if __name__=='__main__':
 with (W/'inputs_watch.lock').open('a') as lock:
  fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB);retries=0
  while not (W/'INPUTS_READY.json').exists():
   active=workers()
   if not active:
    if retries==3:
     (W/'INPUTS_NEEDS_ATTENTION.json').write_text(json.dumps(dict(reason='3 input-copy retries failed; all files retained')));break
    with (W/f'inputs_retry{retries}.log').open('a') as log:p=subprocess.Popen(['python3','-B','-u',script],stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
    active=[p.pid];retries+=1
   (W/'INPUTS_WATCH.json').write_text(json.dumps(dict(utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),adopted_pids=active,retries=retries,status='COPYING_CANONICAL_INPUTS'))+'\n');time.sleep(20)
