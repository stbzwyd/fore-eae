"""Read-only 800-scene FM42 aggregation after the deferred eight-task tail."""
import datetime,fcntl,hashlib,json,os,sys,time,traceback
from pathlib import Path
E=Path(__file__).resolve().parents[2];Q=E/'eval/a100_eval_20261030'
OUT=E/'validation/four_tweaks_20261031/rest480'
os.environ['CUDA_VISIBLE_DEVICES']='';os.environ['JAX_PLATFORMS']='cpu'
sys.path.insert(0,str(E/'eval'))
def read(p):
 try:return json.loads(Path(p).read_text())
 except FileNotFoundError:return {}
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def now():return datetime.datetime.now(datetime.timezone.utc).isoformat()
def atomic(p,v):
 p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);t=p.with_name(p.name+'.tmp');t.write_text(json.dumps(v,indent=2));os.replace(t,p)
def collect():
 import evaluation_terminal_report_20261030 as terminal
 plan=read(Q/'REST480_PLAN.json');state=read(Q/'runtime/state.json');pointer=read(Q/'QUEUE_REVISION_CURRENT.json');registry=read(pointer['registry']);byname={j['name']:j for j in registry['jobs']};jobs=[];pending=[]
 for n in plan['baseline_jobs']+plan['shards']:
  rec=state.get('jobs',{}).get(n,{});actual=read(Path(rec.get('attempt_dir','/missing'))/'job.json') or byname[n]
  if terminal.completed(actual):jobs.append(actual)
  else:pending.append(dict(name=n,status=rec.get('status','PENDING')))
 if pending:
  atomic(OUT/'heartbeat.json',dict(utc=now(),pid=os.getpid(),complete_jobs=len(jobs),pending=pending));return False
 assert len({(j['checkpoint'],j['training_seed'],j['batch_id'],j['machine'],j['replicate'],j['service'],j['guidance_scale']) for j in jobs})==1
 rows=terminal.whole_rows(jobs)
 tasks=sorted({k[0] for k in rows});assert len(tasks)==8 and set(rows)=={(t,e) for t in tasks for e in range(100)}
 for row in rows.values():
  assert row['checkpoint']==jobs[0]['checkpoint']
  assert row['execute']==25 and row['replicate']==0
 import e0_v11
 stats=e0_v11.paired_stats(sorted(rows),[rows],lambda r:bool(r['success']))
 provenance={}
 for j in jobs:
  for task in j['tasks']:
   for episode in j['episodes']:
    p=Path(j['out'])/task/f'episode{episode:03d}'/'result.json';provenance[str(p)]=sha(p)
 result=dict(status='COMPLETE',utc=now(),machine=jobs[0]['machine'],batch_id=jobs[0]['batch_id'],checkpoint=jobs[0]['checkpoint'],seed=42,replicate=0,n=800,successes=sum(bool(r['success']) for r in rows.values()),rate=stats['means'][0],ci95=stats['ci95'][0],ci_method='2000 scene-bootstrap draws, seed0; descriptive single-model estimate',by_task={t:dict(n=100,successes=sum(bool(r['success']) for k,r in rows.items() if k[0]==t)) for t in tasks},source_sha256=provenance,plan_sha256=sha(Q/'REST480_PLAN.json'),note='Same original batch and frozen scenes; not an extra method comparison. Prior160 and320 summaries remain retained.')
 p=OUT/'FM42_800.json'
 if not p.exists():
  with p.open('x') as f:json.dump(result,f,indent=2)
 import results_ledger_20261030 as ledger
 ledger.append([dict(evaluation_id='a100_round2_20261030_v1/fm42/full800',name='FM42 original160+screen2_160+tail480',status='COMPLETE',seed=42,eval_machine=result['machine'],eval_batch=result['batch_id'],eval_set_n='800;100/task;rep0',whole=f"{result['successes']}/800;CI95 {result['ci95']}",verdict='Descriptive matched-budget baseline only; not method-effect evidence',sources=[str(p)])])
 atomic(OUT/'heartbeat.json',dict(utc=now(),pid=os.getpid(),status='COMPLETE',report=str(p)));return True
def main():
 OUT.mkdir(parents=True,exist_ok=True)
 with (OUT/'report.lock').open('a') as lock:
  fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB);deadline=time.monotonic()+14*86400
  while time.monotonic()<deadline:
   try:
    if collect():return
   except Exception:atomic(OUT/'error.json',dict(utc=now(),error=traceback.format_exc()))
   time.sleep(180)
if __name__=='__main__':main()
