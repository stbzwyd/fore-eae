"""Finite CPU reporting sidecar; report/bootstrap work never holds a GPU slot."""
import datetime,fcntl,hashlib,json,os,signal,subprocess,time,uuid
from pathlib import Path
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[1];WORK=HERE/'runtime';D=WORK/'reporting'
def now():return datetime.datetime.now(datetime.timezone.utc).isoformat()
def read(p):
 try:return json.loads(Path(p).read_text())
 except FileNotFoundError:return {}
def atomic(p,v):
 p.parent.mkdir(exist_ok=True,parents=True);q=p.with_name(p.name+'.'+uuid.uuid4().hex+'.tmp');q.write_text(json.dumps(v,indent=2)+'\n');os.replace(q,p)
def main():
 D.mkdir(exist_ok=True,parents=True)
 with (D/'reporter.lock').open('a') as guard:
  fcntl.flock(guard,fcntl.LOCK_EX|fcntl.LOCK_NB);state=read(D/'state.json');state.setdefault('tasks',{});deadline=time.monotonic()+72*3600
  while time.monotonic()<deadline:
   state.update(pid=os.getpid(),heartbeat_utc=now(),phase='WAIT_TERMINAL_TASKS');atomic(D/'state.json',state)
   # Bind newly started attempts once, using their actual immutable job/registry.
   ctrl_running=read(WORK/'state.json')
   for row in ctrl_running.get('jobs',{}).values():
    if row.get('status')!='RUNNING' or not row.get('attempt_dir'):continue
    attempt=Path(row['attempt_dir']);job=read(attempt/'job.json')
    if not job or not (Path(job['out'])/'spec.json').exists():continue
    task=dict(registry=str(attempt/'registry.json'),name=job['name'],status='RUNNING',attempt_dir=str(attempt));key=hashlib.sha256(json.dumps(task,sort_keys=True).encode()).hexdigest();target=WORK/'report_tasks'/(key+'.json')
    if not target.exists():atomic(target,task)
   for p in sorted((WORK/'report_tasks').glob('*.json')):
    if state['tasks'].get(p.stem,{}).get('status') in ['COMPLETE','FAILED']:continue
    task=read(p);record=state['tasks'].setdefault(p.stem,dict(attempt=-1));attempt=record['attempt']+1;folder=D/p.stem/('attempt'+str(attempt));folder.mkdir(exist_ok=True,parents=True);record.update(attempt=attempt,status='RUNNING',task=str(p));atomic(D/'state.json',state)
    commands=[['/usr/bin/python3','-B',str(ROOT/'eval/evaluation_provenance_20261030.py'),'--registry',task['registry'],'--job',task['name'],'--status',task['status']],['/usr/bin/python3','-B',str(ROOT/'eval/evaluation_terminal_report_20261030.py'),'--registry',task['registry'],'--job',task['name'],'--status',task['status'],'--attempt-dir',task['attempt_dir']]];results=[]
    for i,cmd in enumerate(commands):
     with (folder/('stage'+str(i)+'.log')).open('a') as out:child=subprocess.Popen(cmd,cwd=ROOT,env=dict(os.environ,CUDA_VISIBLE_DEVICES='',JAX_PLATFORMS='cpu',OMP_NUM_THREADS='8',OPENBLAS_NUM_THREADS='1'),stdin=subprocess.DEVNULL,stdout=out,stderr=subprocess.STDOUT)
     pid=child.pid;ticks=Path('/proc',str(pid),'stat').read_text().rsplit(')',1)[1].split()[19];end=time.monotonic()+1800
     while child.poll() is None and time.monotonic()<end:
      state.update(phase='REPORTING',active_task=p.stem,report_child_pid=pid,heartbeat_utc=now());atomic(D/'state.json',state);time.sleep(10)
     if child.poll() is None:
      current=Path('/proc',str(pid),'stat')
      if current.exists() and current.read_text().rsplit(')',1)[1].split()[19]==ticks:os.kill(pid,signal.SIGTERM)
      results.append(dict(command=cmd,returncode='CPU_REPORT_TIMEOUT'));break
     results.append(dict(command=cmd,returncode=child.returncode))
     # Incomplete raw JSON from a provenance read is recorded; terminal metrics
     # still run. Scientific evaluation status is independent of reporting.
    passed=bool(results) and results[-1]['returncode']==0;record.update(status='COMPLETE' if passed else 'FAILED' if attempt>=2 else 'RETRY_PENDING',results=results,finished_utc=now());atomic(folder/'RESULT.json',record);atomic(D/'state.json',state)
   ctrl=read(WORK/'state.json');known={p.stem for p in (WORK/'report_tasks').glob('*.json')};terminal={k for k,v in state['tasks'].items() if v.get('status') in ['COMPLETE','FAILED']};all_done=known<=terminal
   if ctrl.get('phase') in ['COMPLETE','COMPLETE_WITH_FAILURES','SMOKE_TECHNICAL_FAILURE'] and all_done:atomic(D/'COMPLETE.json',dict(status='COMPLETE',utc=now(),tasks=state['tasks']));return 0
   time.sleep(15)
  return 5
if __name__=='__main__':raise SystemExit(main())
