"""Finite read-only metrics plus immutable fixed-expert views; raw rows never change."""
import argparse,datetime,fcntl,hashlib,json,os,subprocess,sys,time,traceback,uuid
from pathlib import Path
os.environ['CUDA_VISIBLE_DEVICES']='';os.environ['JAX_PLATFORMS']='cpu'
E=Path(__file__).resolve().parents[2];HERE=Path(__file__).resolve().parent;QUEUE=E/'eval/a100_eval_20261030';OUT=E/'validation/four_tweaks_20261031/reports';sys.path.insert(0,str(E/'eval'))
def read(p,default=None):
 try:return json.loads(Path(p).read_text())
 except FileNotFoundError:return {} if default is None else default

def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def now():return datetime.datetime.now(datetime.timezone.utc).isoformat()
def atomic(p,v):
 p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);q=p.with_name(p.name+'.'+uuid.uuid4().hex+'.tmp');q.write_text(json.dumps(v,indent=2)+'\n');os.replace(q,p)
def once(p,v):
 p=Path(p);p.parent.mkdir(parents=True,exist_ok=True)
 if p.exists():return
 with p.open('x') as f:json.dump(v,f,indent=2);f.write('\n')

def actual(job,state):
 r=state.get('jobs',{}).get(job['name'],{});d=Path(r.get('attempt_dir','/missing'))/'job.json'
 return read(d) if d.exists() else job

def assemble(plan,state):
 built=[]
 for comp in plan.get('composites',[]):
  target=E/'eval/results'/comp['name'];marker=target/'E0_COMPOSITE_MANIFEST.json'
  if marker.exists():built.append(dict(comp['job_identity'],name=comp['name'],out=str(target),kind='e0',panel='original'));continue
  entries=[];waiting=False;first_spec=None
  for source in comp['sources']:
   current=actual(dict(name=source['source_run'],out=source['source_out']),state);root=Path(current['out'])
   for scene in source['scenes']:
    folder=root/scene['task']/f"episode{scene['episode']:03d}";rp=folder/'result.json';ep=folder/'expert.pkl'
    if not rp.exists() or not ep.exists():waiting=True;break
    row=read(rp)
    if not row.get('complete') or row.get('skipped'):waiting=True;break
    if sha(ep)!=scene['expert_sha256']:raise ValueError('Expert cache mismatch in immutable composite: '+str(ep))
    ident=comp['job_identity']
    if Path(row['checkpoint'])!=Path(ident['checkpoint']):raise ValueError('Composite checkpoint mismatch')
    if first_spec is None:first_spec=read(root/'spec.json')
    entries.append(dict(task=scene['task'],episode=scene['episode'],source_run=current.get('name',source['source_run']),source_dir=str(folder),source_result=str(rp),source_result_sha256=sha(rp),source_expert=str(ep),expert_sha256=scene['expert_sha256'],source_role=source['role']))
   if waiting:break
  if waiting or len(entries)!=comp['expected_scenes']:continue
  if len({(x['task'],x['episode']) for x in entries})!=160:raise ValueError('Composite panel coverage not160unique')
  target.mkdir(parents=True,exist_ok=True)
  for x in entries:
   dst=target/x['task']/f"episode{x['episode']:03d}";dst.parent.mkdir(exist_ok=True)
   if dst.is_symlink():
    if dst.resolve()!=Path(x['source_dir']).resolve():raise ValueError('Existing composite link changed')
   else:dst.symlink_to(x['source_dir'],target_is_directory=True)
  spec=dict(first_spec,name=comp['name'],out=str(target),expert_source=comp['expert_panel']['root'],tasks=sorted({x['task'] for x in entries}),episodes=list(range(20)))
  once(target/'spec.json',spec);once(target/'summary.json',dict(name=comp['name'],complete=True,episodes=160,expected=160,protocol='fixed_expert160_composite',raw_success_not_follow_metric=True))
  once(marker,dict(schema='e0_fixed_expert160_composite_v1',created_utc=now(),job_identity=comp['job_identity'],expert_panel=comp['expert_panel'],expected_scenes=160,scenes=entries,selection_rule=plan['selection_rule'],plan_sha256=sha(QUEUE/'E0_REPAIR_COMPOSITE_PLAN.json')))
  built.append(dict(comp['job_identity'],name=comp['name'],out=str(target),kind='e0',panel='original'))
 return built

def complete(job):
 s=read(Path(job['out'])/'summary.json')
 return s.get('complete') is True and s.get('episodes')==s.get('expected')==160

def record(job,panel_result,output,status='COMPLETE_FIXED_PANEL'):
 import results_ledger_20261030 as ledger
 if job['kind']=='e0':
  fields={'arm':'arm','object':'object_endpoint','push':'grasp_push','remaining':'remaining_motion','step':'step'}
  cells=panel_result['panels'];panels={k:f"{cells[f]['successes'][job['name']]}/{cells[f]['n']}" for k,f in fields.items() if cells.get(f,{}).get('status')=='COMPLETE'};whole='E0; whole separately'
 else:panels={};s=read(Path(job['out'])/'summary.json');whole=f"{s['successes']}/160"
 ledger.append([dict(evaluation_id=job['name'],name=job['name'],status=status,seed=job['training_seed'],eval_machine=job['machine'],eval_batch=job['batch_id'],eval_set_n=f"{job['panel']};160 scenes;rep{job['replicate']}",panels=panels,whole=whole,verdict='Fixed-cache and matched protocol; no automatic scientific promotion',sources=[str(output)])])

def run_once():
 import six_panel_report_20261027_r2 as six
 import evaluation_terminal_report_20261030 as terminal
 OUT.mkdir(parents=True,exist_ok=True);state=read(QUEUE/'runtime/state.json');pointer=read(QUEUE/'QUEUE_REVISION_CURRENT.json');registry=read(pointer.get('registry',pointer.get('path',str(QUEUE/'manifest.frozen.json'))))
 # Support the deployment pointer without assuming its field name.
 if not registry.get('jobs'):
  candidates=[v for v in pointer.values() if isinstance(v,str) and v.endswith('.json') and Path(v).is_file()]
  registry=next((read(x) for x in candidates if read(x).get('jobs')),registry)
 plan=read(QUEUE/'E0_REPAIR_COMPOSITE_PLAN.json');jobs=assemble(plan,state)
 for j in registry.get('jobs',[]):
  if j.get('disabled') or j.get('smoke'):continue
  a=actual(j,state)
  if a['kind']=='e0' and (not a.get('expert_panel') or len(a.get('tasks',[]))*len(a.get('episodes',[]))!=160):continue
  if complete(a):jobs.append(a)
 jobs=list({j['name']:j for j in jobs}.values());done=[];errors=[]
 for job in jobs:
  path=OUT/'singles'/f"{job['name']}.json"
  if path.exists():done.append(str(path));continue
  try:
   if job['kind']=='e0':result,detail=six.six_e0([job['name']])
   else:result=read(Path(job['out'])/'summary.json');detail=None
   once(path,dict(created_utc=now(),job=job,result=result,detail=detail,summary_sha256=sha(Path(job['out'])/'summary.json')));record(job,result,path);done.append(str(path))
  except Exception:errors.append(dict(job=job['name'],error=traceback.format_exc()))
 for method in jobs:
  if method['case'] in ('fm42','fm43'):continue
  base_case='fm43' if method['training_seed']==43 else 'fm42'
  bs=[j for j in jobs if j['case']==base_case and all(j.get(k)==method.get(k) for k in ('kind','panel','replicate','batch_id','machine'))]
  if len(bs)!=1:continue
  base=bs[0];path=OUT/'pairs'/f"{method['name']}__vs__{base['name']}.json"
  if path.exists():continue
  try:
   if method['kind']=='e0':result,detail=six.six_e0([base['name'],method['name']])
   else:result=terminal.whole_pair(base,method);detail=None
   once(path,dict(created_utc=now(),baseline=base,method=method,result=result,detail=detail,source_summaries={j['name']:sha(Path(j['out'])/'summary.json') for j in (base,method)}));record(method,result,path,'PAIRED_FIXED_PANEL')
  except Exception:errors.append(dict(pair=[base['name'],method['name']],error=traceback.format_exc()))
 atomic(OUT/'heartbeat.json',dict(utc=now(),pid=os.getpid(),single_reports=len(done),jobs=len(jobs),errors=errors))
 return errors

def main():
 p=argparse.ArgumentParser();p.add_argument('--once',action='store_true');a=p.parse_args();OUT.mkdir(parents=True,exist_ok=True)
 with (OUT/'report.lock').open('a') as lock:
  fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
  deadline=time.monotonic()+14*86400
  while True:
   try:run_once()
   except Exception:atomic(OUT/'last_error.json',dict(utc=now(),error=traceback.format_exc()))
   if a.once or time.monotonic()>deadline:break
   time.sleep(90)
if __name__=='__main__':main()
