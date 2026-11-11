"""Task-only execution split of the already approved no-CF core160 panel."""
import datetime,fcntl,hashlib,importlib.util,json,os,signal,shutil,threading,time
from pathlib import Path
E=Path(__file__).resolve().parents[2];W=E/'validation/closed_loop_20261110';H=W/'core160_parallel_20261111'
PARENT='closed1110_nocf_20261110_bn_s42__core160_r0'
def read(p):
 try:return json.loads(Path(p).read_text())
 except FileNotFoundError:return {}
def atomic(p,x):
 p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);q=p.with_name(p.name+f'.{os.getpid()}.tmp');q.write_text(json.dumps(x,indent=2)+'\n');q.replace(p)
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def utc():return datetime.datetime.now(datetime.timezone.utc).isoformat()
def register():
 H.mkdir(parents=True,exist_ok=True)
 if (H/'MANIFEST.json').exists():return read(H/'MANIFEST.json')
 parent=next(j for j in read(W/'MANIFEST.json')['jobs'] if j['name']==PARENT);d=read(parent['descriptor']);out=Path(d['out'])
 done={t:sum((out/t/f'episode{ep:03d}/result.json').exists() for ep in d['episodes']) for t in d['tasks']}
 current=next(t for t in d['tasks'] if done[t]<len(d['episodes']));remaining=d['tasks'][d['tasks'].index(current)+1:]
 assert remaining and all(done[t]==0 for t in remaining),done
 jobs=[]
 for i,t in enumerate(remaining):
  name=PARENT+'__task_'+t;desc=H/'descriptors'/(name+'.json');subout=H/'results'/name
  x=dict(d,name=name,tasks=[t],out=str(subout),machine='a100-1',freeze_parent_job=PARENT,purpose='Parallel remaining task; original scene/noise/execute25 unchanged')
  atomic(desc,x);j=dict(parent,name=name,descriptor=str(desc),summary=str(subout/'summary.json'),assigned_host='a100-1',freeze_parent_job=PARENT,purpose=x['purpose'])
  j['command']=list(parent['command']);j['command'][j['command'].index('--job')+1]=str(desc);jobs.append(j)
 plan=dict(utc=utc(),parent=parent,parent_descriptor_sha256=sha(parent['descriptor']),current_task=current,done_at_registration=done,original_out=str(out),original_host='a100-2',original_started=read(W/'jobs'/PARENT/'attempt0/STARTED.json'),remaining_tasks=remaining,protocol='Same checkpoint, core160 scenes, episodes20-39, replicate0, execute25; only execution partition changes',original_results_preserved=True)
 atomic(H/'PLAN.json',plan);atomic(H/'MANIFEST.json',dict(utc=utc(),jobs=jobs,freeze_parent_job=PARENT));return read(H/'MANIFEST.json')
def jobs():return read(H/'MANIFEST.json').get('jobs',[])
def merge():
 plan=read(H/'PLAN.json')
 if not plan:return {}
 out=Path(plan['original_out']);added=[]
 for j in jobs():
  d=read(j['descriptor']);t=d['tasks'][0]
  for ep in d['episodes']:
   src=Path(d['out'])/t/f'episode{ep:03d}/result.json';dst=out/t/f'episode{ep:03d}/result.json'
   if not src.exists():continue
   if dst.exists():
    if sha(src)!=sha(dst):raise RuntimeError('Conflicting complete scene: '+str(dst))
   else:
    dst.parent.mkdir(parents=True,exist_ok=True);tmp=dst.with_suffix('.merge_tmp');shutil.copyfile(src,tmp);tmp.replace(dst)
   added.append(dict(task=t,episode=ep,source=str(src),sha256=sha(src),host=(read(W/'jobs'/j['name']/'attempt0/STARTED.json').get('host') or j['assigned_host'])))
 # Native summary code is reused; output and original spec are unchanged.
 s=importlib.util.spec_from_file_location('core_summary',E/'eval/eae_launch.py');m=importlib.util.module_from_spec(s);s.loader.exec_module(m)
 summary=m.summarize(read(out/'spec.json'))
 atomic(H/'MERGE.json',dict(utc=utc(),status='COMPLETE' if summary['complete'] else 'PARTIAL',summary=summary,shard_rows=added,unique_task_episode=True))
 return summary
def handoff():
 H.mkdir(parents=True,exist_ok=True)
 with (H/'handoff.lock').open('a') as lock:
  try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
  except BlockingIOError:return
  if (H/'HANDOFF.json').exists():return
  plan=read(H/'PLAN.json');d=read(plan['parent']['descriptor']);out=Path(plan['original_out']);t=plan['current_task']
  s=importlib.util.spec_from_file_location('core_ids',E/'validation/coverage_drain_20261109/reload_cpu_controllers.py');m=importlib.util.module_from_spec(s);s.loader.exec_module(m)
  owner=plan['original_started']['owner']
  while not all((out/t/f'episode{ep:03d}/result.json').exists() for ep in d['episodes']):
   try:r=m.identity(owner['pid'])
   except OSError:raise RuntimeError('Original runner disappeared before task boundary')
   if r['start_ticks']!=owner['start_ticks']:raise RuntimeError('Original PID changed')
   time.sleep(.2)
  rows={}
  for p in Path('/proc').iterdir():
   if p.name.isdigit():
    try:rows[int(p.name)]=m.identity(int(p.name))
    except (OSError,ValueError,IndexError):pass
  r=rows.get(owner['pid']);assert r and r['start_ticks']==owner['start_ticks'] and r['uid']==os.getuid() and any(PARENT in x for x in r['argv'])
  selected={owner['pid']};depth={owner['pid']:0}
  while True:
   new={p for p,r in rows.items() if r['ppid'] in selected and p not in selected}
   if not new:break
   for p in new:depth[p]=depth[rows[p]['ppid']]+1
   selected|=new
  assert all(rows[p]['uid']==os.getuid() for p in selected)
  before=dict(utc=utc(),status='TASK_BOUNDARY_HANDOFF',task_completed=t,identities=[rows[p] for p in selected],original_started=plan['original_started'],scientific_failure=False)
  atomic(H/'HANDOFF_BEFORE.json',before)
  sent=[]
  for p in sorted(selected,key=lambda p:depth[p],reverse=True):
   try:now=m.identity(p)
   except OSError:continue
   assert now['uid']==rows[p]['uid'] and now['start_ticks']==rows[p]['start_ticks'] and now['argv']==rows[p]['argv']
   try:os.kill(p,signal.SIGTERM);sent.append(p)
   except ProcessLookupError:pass
  atomic(H/'HANDOFF.json',dict(before,utc_completed=utc(),signals_sent=sent,status='ORIGINAL_TASK_FINISHED_REMAINDER_DELEGATED',results_preserved=True))
  if read(W/'jobs'/PARENT/'TERMINAL.json').get('status')!='COMPLETE':
   atomic(W/'jobs'/PARENT/'TERMINAL.json',dict(status='DELEGATED',utc=utc(),host='a100-2',scientific_failure=False,execution_partition=str(H/'PLAN.json'),handoff_receipt=str(H/'HANDOFF.json'),completed_scenes_preserved=True))
def start_handoff_thread(host):
 if host!='a100-2' or not (H/'PLAN.json').exists():return
 def target():
  try:handoff()
  except Exception as e:atomic(H/'HANDOFF_ERROR.json',dict(utc=utc(),error=repr(e)))
 threading.Thread(target=target,name='core160-boundary-handoff',daemon=True).start()
def parent_refresh(job):
 if job['name']!=PARENT or not (H/'PLAN.json').exists():return None
 summary=read(job['summary'])
 if summary.get('complete'):
  terminal=dict(status='COMPLETE',utc=utc(),host='MULTI_A100_TASK_PARTITION',summary=summary,execution_partition=str(H/'PLAN.json'),merged_results=str(H/'MERGE.json'))
  atomic(W/'jobs'/PARENT/'TERMINAL.json',terminal);return terminal
 handoff_receipt=read(H/'HANDOFF.json');error=read(H/'HANDOFF_ERROR.json')
 exited=read(W/'jobs'/PARENT/'attempt0/EXIT.json')
 if error or (exited and not handoff_receipt):
  return dict(status='HANDOFF_ERROR',host='a100-2',summary=summary,error=error or {'reason':'Original runner exited before boundary handoff','exit':exited},action='No automatic parent restart; preserve completed scenes and inspect one technical retry')
 return dict(status='DELEGATED' if handoff_receipt else 'RUNNING',host='a100-2',gpu=None if handoff_receipt else 6,summary=summary,execution_partition=str(H/'PLAN.json'),original_task=read(H/'PLAN.json')['current_task'],handoff=handoff_receipt.get('status','CURRENT_TASK_RUNNING'))
if __name__=='__main__':
 import argparse
 p=argparse.ArgumentParser();p.add_argument('--register',action='store_true');p.add_argument('--handoff',action='store_true');a=p.parse_args()
 if a.register:print(json.dumps(register()))
 if a.handoff:handoff()
