"""Finite CPU table refresh while the authorized repeat batch is active."""
import fcntl,json,os,time,datetime,traceback
from pathlib import Path
import build as builder
import importlib
E,W=builder.E,builder.W
with (W/'watch.lock').open('a') as lock:
 fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
 for iteration in range(864):
  try:
   importlib.reload(builder).build();status='REFRESHED'
  except Exception:
   status='REFRESH_ERROR';(W/f'error_{time.time_ns()}.txt').write_text(traceback.format_exc())
  batch=E/'validation/bigdiff_rep1_20261116';manifest=json.loads((batch/'MANIFEST.json').read_text())
  terminal=all((batch/'jobs'/j['name']/'TERMINAL.json').exists() for j in manifest['jobs'])
  (W/'WATCH.json').write_text(json.dumps(dict(pid=os.getpid(),utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),status=status,batch_terminal=terminal,interval=300)))
  if terminal and status=='REFRESHED':break
  time.sleep(300)
