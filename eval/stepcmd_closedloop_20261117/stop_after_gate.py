from closed_common import *
import signal
reason='Expert task succeeds but execute50 boundary-only step judge misses transient grasp completion; stop by G4 acceptance rule.'
atomic(W/'STOP_REQUEST.json',dict(utc=now(),reason=reason,training_touched=False))
stopped=[]
for proc in Path('/proc').iterdir():
 if not proc.name.isdigit():continue
 try:args=(proc/'cmdline').read_bytes().split(b'\0');parts=[x.decode(errors='replace') for x in args if x]
 except (OSError,PermissionError):continue
 if str(H/'controller.py') in parts or (str(H/'expert.py') in parts and '--limit' not in parts):
  try:os.kill(int(proc.name),signal.SIGTERM);stopped.append(dict(pid=int(proc.name),args=parts))
  except ProcessLookupError:pass
atomic(W/'STOP_RECEIPT.json',dict(utc=now(),reason=reason,owned_processes=stopped))
atomic(W/'STATUS.json',dict(utc=now(),status='STOPPED_EXPERT_PILOT_GATE',reason=reason,model_rollouts_started=False,remaining_pilots='already-running single scene pilots allowed to finish'))
print(json.dumps(stopped))
