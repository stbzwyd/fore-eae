"""CPU follow-up: append newly available P scenes; keep completed replays."""
from pathlib import Path
import json,time,subprocess,hashlib,fcntl
E=Path(__file__).resolve().parents[2];H=Path(__file__).resolve().parent;W=E/'validation/blocks_attribution_20261106'
with (W/'followup.lock').open('a') as guard:
 fcntl.flock(guard,fcntl.LOCK_EX|fcntl.LOCK_NB)
 for _ in range(7*24*12):
  if not (W/'RECONSTRUCTION_EXIT.json').exists():time.sleep(300);continue
  subprocess.run(['/data/yandong.wang/workspace/shared/envs/openpi-fore-v2/bin/python','-B',str(H/'report.py')])
  latest=json.loads((W/'LATEST.json').read_text());rows=json.loads(Path(latest['report']).read_text())['rows'];pending=json.loads((W/'REPLAY_PENDING.json').read_text());sources={r['source'] for r in pending['rows']}
  pending['rows'] += [r for r in rows if r['model']=='P' and r['environment']=='hard' and r['source'] not in sources]
  (W/'REPLAY_PENDING.json').write_text(json.dumps(pending,indent=2)+'\n');missing=[]
  for r in pending['rows']:
   key=hashlib.sha256(r['source'].encode()).hexdigest()[:20]
   if not (W/'reconstructed'/(key+'.json')).exists() and not (W/'reconstructed'/(key+'_error.json')).exists():missing.append(r)
  if missing:
   (W/'RECONSTRUCTION_EXIT.json').rename(W/('RECONSTRUCTION_EXIT_'+str(time.time_ns())+'.json'))
   with (W/'followup_reconstruct.log').open('ab') as log:p=subprocess.Popen(['/usr/bin/python3','-B','-u',str(H/'reconstruct.py')],stdout=log,stderr=subprocess.STDOUT,stdin=subprocess.DEVNULL)
   p.wait()
  pstate=json.loads((E/'validation/hard3_20261105/a100_runtime/nodes/a100-3/CURRENT.json').read_text())['jobs'];pdone=all(r['status'] in ['COMPLETE','FAILED'] for n,r in pstate.items() if n.startswith('hard3p_20261106'))
  if pdone and not missing:(W/'ALL_AVAILABLE_ROWS_ATTRIBUTED.json').write_text(json.dumps(dict(status='COMPLETE_AVAILABLE_ROWS',retained_unknowns=True))+'\n');break
  time.sleep(300)
