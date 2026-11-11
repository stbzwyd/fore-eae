"""Retain original zero-scene failures, authorize one retry of each first task."""
import datetime,fcntl,hashlib,json
from pathlib import Path
E=Path(__file__).resolve().parents[2];W=E/'validation/scaleup50_reuse_20261110';O=Path(__file__).resolve().parent
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
def read(p):return json.loads(p.read_text())
def write(p,d):p.write_text(json.dumps(d,indent=2)+'\n')
assert read(O/'HIST50_REPAIR_CPU.json')['status']=='PASS'
jobs=[j for j in read(W/'MANIFEST.json')['jobs'] if j['task']=='adjust_bottle'];assert len(jobs)==2
rows=[]
for j in jobs:
 d=W/'jobs'/j['name']
 with (d/'job.lock').open('a') as lock:
  fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
  marker=d/'DATA_FACTORY_TECHNICAL_RETRY.json'
  if marker.exists():rows.append(read(marker));continue
  p=d/'TERMINAL.json';t=read(p)
  assert t['status']=='FAILED' and t['attempt']==0 and (d/'attempt0/EXIT.json').is_file() and not (d/'attempt1').exists()
  assert not list(Path(j['summary']).parent.rglob('result.json'))
  source=d/'attempt0/official_runtime/logs/policy.log'
  assert "'CraftDataFactory' object has no attribute 'repo_id'" in source.read_text()
  dest=d/'attempt0/TERMINAL_FAILED_DATA_FACTORY.json';digest=sha(p);p.rename(dest)
  value=dict(job=j['name'],checkpoint=j['checkpoint'],retry_attempt=1,max_additional_attempts=1,
   reason='Wrapped CraftDataFactory repo_id access failed before model loading; zero scenes executed',
   archived_terminal=str(dest),old_terminal=str(p),terminal_sha256=digest,policy_failure_log=str(source),policy_failure_sha256=sha(source),
   frozen_descriptor=j['descriptor'],frozen_descriptor_sha256=sha(Path(j['descriptor'])),
   utc=datetime.datetime.now(datetime.timezone.utc).isoformat())
  write(marker,value);rows.append(value)
write(O/'HIST50_RETRY_ARMED.json',dict(status='TWO_FIRST_TASKS_TECHNICAL_RETRY_ONCE',jobs=rows,gpu_signals=0))
print(json.dumps(dict(status='ARMED',jobs=[j['job'] for j in rows])))
