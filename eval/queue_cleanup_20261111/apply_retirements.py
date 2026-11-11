"""Remove retired active registrations; archive old metadata and retain all artifacts."""
import datetime,fcntl,hashlib,json,os,socket
from pathlib import Path
E=Path(__file__).resolve().parents[2];H=Path(__file__).resolve().parent;O=E/'validation/queue_cleanup_20261111';host=socket.gethostname();cluster='h20' if host.startswith('dsw-') else 'a100';O.mkdir(exist_ok=True)
read=lambda p:json.loads(p.read_text()) if p.exists() else {}
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
def atomic(p,v):
 p.parent.mkdir(parents=True,exist_ok=True);q=p.with_name(p.name+'.'+str(os.getpid())+'.partial');q.write_text(json.dumps(v,indent=2)+'\n');q.replace(p)
def archive(p):
 if not p.exists():return None
 dst=O/'archive'/cluster/p.relative_to(E);dst.parent.mkdir(parents=True,exist_ok=True)
 if not dst.exists():dst.write_bytes(p.read_bytes())
 return dict(source=str(p),archive=str(dst),sha256=sha(dst))
r=read(H/'RETIREMENTS.json');names={n for n in r['retired_training_names'] if not n.startswith('officialinit')};assert len(names)==4
locks=[];rows=[]
for name in names:
 d=E/'training/coverage_20261109/runtime/jobs'/name;d.mkdir(parents=True,exist_ok=True);f=(d/'job.lock').open('a');fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB);locks.append(f)
 assert not list(d.glob('jobs/*/STARTED.json')) and not (d/'ASSIGNED.json').exists(),name
 atomic(d/'CANCELLED_BY_USER_20261111.json',dict(status='RETIRED_BY_USER',job=name,never_started=True,reason=r['reason'],utc=r['utc'],previous_terminal=read(d/'TERMINAL.json')))
for filename in ('REGISTRY.json','READY_H20.json'):
 p=E/'training/coverage_20261109'/filename;v=read(p);rows.append(archive(p))
 if filename=='REGISTRY.json':v['jobs']=[j for j in v['jobs'] if j['name'] not in names]
 else:v['jobs']={n:x for n,x in v['jobs'].items() if n not in names}
 v['retirement_manifest']=str(H/'RETIREMENTS.json');atomic(p,v)
if cluster=='a100':
 for area,key in [('coverage_20261109','coverage'),('selectivity_20261110','selectivity')]:
  w=E/'validation'/area;original=read(w/'MANIFEST.json');rows.append(dict(source=str(w/'MANIFEST.json'),sha256=sha(w/'MANIFEST.json'),retained_original=True))
  for job in original['jobs']:
   terminal=read(w/'jobs'/job['name']/'TERMINAL.json')
   assert terminal.get('status') in ('COMPLETE','PAUSED_BY_USER_RESEARCH_FOCUS_20261109'),(job['name'],terminal)
  atomic(w/'ACTIVE_MANIFEST.json',dict(status='RETIRED_BY_USER',jobs=[],original_manifest=str(w/'MANIFEST.json'),original_sha256=sha(w/'MANIFEST.json'),retirement_manifest=str(H/'RETIREMENTS.json')))
 for rel,key in [('training/official_init_20261104/runtime','official_init'),('validation/scaleup_20261104/runtime','scaleup50_fresh')]:
  d=E/rel;rows.append(archive(d/'CURRENT.json'));atomic(d/'CANCELLED_BY_USER_20261111.json',dict(status='RETIRED_BY_USER',queue=key,utc=r['utc'],reason=r['reason'],prior_current=read(d/'CURRENT.json')))
  atomic(d/'CURRENT.json',dict(phase='RETIRED_BY_USER',queue=key,utc=r['utc'],new_dispatch_enabled=False,retirement_manifest=str(H/'RETIREMENTS.json')))
value=dict(status='ACTIVE_REGISTRATIONS_REMOVED',host=host,cluster=cluster,utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),removed_training=sorted(names),removed_evaluation_names=r['retired_eval_names'] if cluster=='a100' else [],completed_eval_removed_from_active=107 if cluster=='a100' else 0,archives=rows,gpu_signals=0,results_checkpoints_source_retained=True)
atomic(O/f'APPLIED_{cluster}.json',value);print(json.dumps(dict(status=value['status'],cluster=cluster,training_removed=len(names),cancelled_eval_removed=len(value['removed_evaluation_names']),completed_eval_retired=value['completed_eval_removed_from_active'])))
