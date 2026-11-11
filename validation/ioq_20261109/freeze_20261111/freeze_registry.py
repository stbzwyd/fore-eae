import datetime,fcntl,json,os,hashlib
from pathlib import Path
E=Path(__file__).resolve().parents[3];W=E/'validation/ioq_20261109';O=Path(__file__).resolve().parent
read=lambda p:json.loads(p.read_text()) if p.exists() else {}
def atomic(p,v):
 p.parent.mkdir(parents=True,exist_ok=True);t=p.with_name(p.name+'.'+str(os.getpid())+'.tmp');t.write_text(json.dumps(v,indent=2)+'\n');t.replace(p)
now=datetime.datetime.now(datetime.timezone.utc).isoformat();freeze=dict(status='FROZEN_BY_USER',utc=now,new_dispatch_allowed=False,allow_existing_added8_to_finish=True,stop_core='ioq1109_ioq_20261109_bn32_s42__core160_r0',reason='claude-experiment-freeze-20261111 user approval; no new IOQ evaluations')
atomic(W/'FREEZE_20261111.json',freeze)
m=read(W/'MANIFEST.json');archive=O/'MANIFEST.before_freeze.json'
if not archive.exists():archive.write_bytes((W/'MANIFEST.json').read_bytes())
rows=[]
for j in m['jobs']:
 d=W/'jobs'/j['name'];d.mkdir(parents=True,exist_ok=True)
 if (d/'TERMINAL.json').exists():rows.append(dict(name=j['name'],action='EXISTING_TERMINAL_RETAINED',status=read(d/'TERMINAL.json').get('status')));continue
 started=list(d.glob('attempt*/STARTED.json'))
 if started:rows.append(dict(name=j['name'],action='STARTED_RETAINED',starts=[str(x) for x in started]));continue
 with (d/'job.lock').open('a') as lock:
  fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB);assert not list(d.glob('attempt*/STARTED.json'))
  value=dict(status='FROZEN',utc=now,job=j['name'],never_started=True,reason=freeze['reason'],scientific_failure=False)
  atomic(d/'TERMINAL.json',value);rows.append(dict(name=j['name'],action='FROZEN'))
atomic(O/'REGISTRY_FROZEN.json',dict(status='FROZEN_NO_NEW_IOQ',utc=now,rows=rows,frozen_count=sum(x['action']=='FROZEN' for x in rows),running_preserved=[x['name'] for x in rows if x['action']=='STARTED_RETAINED'],gpu_signals=0));print(json.dumps(dict(status='FROZEN',frozen=sum(x['action']=='FROZEN' for x in rows),started_preserved=sum(x['action']=='STARTED_RETAINED' for x in rows))))
