from pathlib import Path
import json,datetime,subprocess,os,pwd
S=Path('/data/yandong.wang/workspace/fore/h20_shared_20261104')
def read(p):
 try:return json.loads(Path(p).read_text())
 except (OSError,ValueError):return {}
def alive(w):
 try:
  f=Path('/proc',str(w['pid']),'stat').read_text().rsplit(')',1)[1].split()
  return f[0]!='Z' and int(f[19])==w.get('start_ticks',w.get('ticks'))
 except (OSError,KeyError):return False
def proc(pid):
 try:
  p=Path('/proc',str(pid));f=p.joinpath('stat').read_text().rsplit(')',1)[1].split();uid=p.stat().st_uid
  return dict(pid=pid,uid=uid,user=pwd.getpwuid(uid).pw_name,state=f[0],cpu_ticks=int(f[11])+int(f[12]),start_ticks=int(f[19]),argv=p.joinpath('cmdline').read_bytes().decode().split('\0')[:-1],wchan=p.joinpath('wchan').read_text().strip())
 except (OSError,KeyError):return dict(pid=pid,visible=False)
roots={'early':S/'validation/scaleup_20261104_early_h20','hard':S/'validation/hard8_20261104_h20'}
out={'utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),'requests':[]}
for p in sorted((S/'validation/gpu_pool_20261104/nodes/h20-4/requests').glob('*.json')):
 r=read(p)
 if r.get('phase') not in ('ALLOCATED','ADOPTING'):continue
 v=dict(r,path=str(p),owner_alive=alive(r.get('owner',{})))
 root=roots.get(r.get('component'))
 if root:
  attempts=sorted((root/'runtime/jobs'/r['name']).glob('attempt*/STARTED.json'))
  details=[]
  for a in attempts:
   start=read(a);ex=read(a.parent/'EXIT.json');trainer=read(a.parent/'TRAINER_PID.json')
   if ex:continue
   detail=dict(start=start,trainer=trainer,proc=proc(trainer.get('pid',start.get('owner',{}).get('pid',0))),attempt=str(a.parent))
   command=start.get('command',trainer.get('argv',[]));detail['command']=command
   def arg(k):return command[command.index(k)+1] if k in command else None
   if arg('--output'):
    target=Path(arg('--output'));task=arg('--task')
    worker=target/('worker_'+task+'.json');detail['worker']=read(worker);detail['worker_path']=str(worker)
    if worker.exists():detail['worker_mtime_utc']=datetime.datetime.fromtimestamp(worker.stat().st_mtime,datetime.timezone.utc).isoformat()
    files=sorted((target/task).glob('episode*/result.json'));detail['completed_episodes']=len(files);detail['expected_episodes']=20
    detail['episode_outputs']=[dict(path=str(x),episode=read(x).get('episode'),skipped=read(x).get('skipped'),rows=len(read(x).get('rows',[]))) for x in files]
    rowfiles=list((target/task).glob('episode*/rows.json'));detail['written_condition_rows']=sum(len(read(x)) for x in rowfiles)
   log=start.get('log')
   if log and Path(log).is_file():
    log=Path(log);b=log.read_bytes();detail['log_path']=str(log);detail['log_mtime_utc']=datetime.datetime.fromtimestamp(log.stat().st_mtime,datetime.timezone.utc).isoformat();detail['log_tail']=b.replace(b'\x00',b'')[-2000:].decode(errors='replace')
   details.append(detail)
  v['attempts']=details
 out['requests'].append(v)
out['gpu']=subprocess.check_output(['nvidia-smi','--query-gpu=index,uuid,memory.used,utilization.gpu','--format=csv,noheader,nounits'],text=True)
out['apps']=subprocess.check_output(['nvidia-smi','--query-compute-apps=pid,gpu_uuid,used_memory','--format=csv,noheader,nounits'],text=True)
out['processes']=[proc(int(line.split(',')[0])) for line in out['apps'].splitlines() if line.strip()]
print(json.dumps(out))
