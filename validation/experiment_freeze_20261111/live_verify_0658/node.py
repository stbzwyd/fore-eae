"""Read-only actual PID/GPU/progress check for the frozen experiment queues."""
import sys,json,os,socket,subprocess,datetime
from pathlib import Path
E=Path('/data/yandong.wang/workspace/fore/v2/runs/20261020_eae');host='a100-'+socket.gethostname().rsplit('-',1)[1]
def read(p):
 try:return json.loads(Path(p).read_text())
 except FileNotFoundError:return {}
def identity(pid):
 p=Path('/proc')/str(pid);s=p.joinpath('stat').read_text().rsplit(')',1)[1].split()
 return dict(pid=int(pid),start_ticks=int(s[19]),ppid=int(s[1]),uid=p.stat().st_uid,argv=p.joinpath('cmdline').read_bytes().decode().split('\0')[:-1])
procs={}
for p in Path('/proc').iterdir():
 if p.name.isdigit():
  try:
   row=identity(int(p.name))
   if row['uid']==os.getuid():procs[row['pid']]=row
  except (OSError,ValueError,IndexError):pass
raw=subprocess.check_output(['nvidia-smi','--query-compute-apps=pid','--format=csv,noheader,nounits'],text=True,timeout=20)
gpu={int(x) for x in raw.splitlines() if x.strip().isdigit()};rows=[];nodes={}
for area in ['closed_loop_20261110','scaleup50_reuse_20261110','ioq_20261109']:
 root=E/'validation'/area;node=read(root/'nodes'/host/'CURRENT.json');nodes[area]={'utc':node.get('utc'),'phase':node.get('phase'),'owner':node.get('owner')}
 for name,state in node.get('jobs',{}).items():
  if state.get('status')!='RUNNING' or state.get('host')!=host:continue
  run=root/'jobs'/name/('attempt'+str(state.get('attempt',0)));started=read(run/'STARTED.json');owner=started.get('owner',{});proc=procs.get(owner.get('pid'))
  valid=bool(proc and proc['start_ticks']==owner.get('start_ticks') and str(run) in proc['argv'])
  descendants={proc['pid']} if valid else set()
  while True:
   more={p for p,r in procs.items() if r['ppid'] in descendants}-descendants
   if not more:break
   descendants|=more
  desc=read(run/'job.json');summary=state.get('summary',{}) or {};out=Path(desc.get('out','/__missing__'));live=read(out/'summary.json')
  if live:summary=live
  log=run/'native.log';tail=log.read_text(errors='replace')[-4000:] if log.exists() else ''
  rows.append(dict(area=area,name=name,gpu=state.get('gpu'),owner_verified=valid,owner=proc,own_gpu_pids=sorted(descendants&gpu),child_count=len(descendants)-1,progress=summary,summary_path=str(out/'summary.json'),last_log_mtime=log.stat().st_mtime if log.exists() else None,exit=read(run/'EXIT.json'),traceback='Traceback (most recent call last)' in tail))
result=dict(utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),host=host,jobs=rows,nodes=nodes,deadline=read(E/'validation/scaleup50_reuse_20261110/deadline_20261111/nodes'/host/'CURRENT.json'),cards=subprocess.check_output(['nvidia-smi','--query-gpu=index,memory.used,utilization.gpu','--format=csv,noheader'],text=True,timeout=20),signals_sent=[])
(E/'validation/experiment_freeze_20261111/live_verify_0658'/f'{host}.json').write_text(json.dumps(result,indent=2)+'\n')
print(json.dumps(dict(host=host,utc=result['utc'],jobs=[{k:r[k] for k in ('name','gpu','owner_verified','own_gpu_pids','traceback','exit')}|{'done':r['progress'].get('episodes'),'expected':r['progress'].get('expected')} for r in rows],deadline=result['deadline'].get('phase'),cards=result['cards'])))
