"""Bounded read-only evidence monitor; never mutates training or owns GPU work."""
from pathlib import Path
import datetime,json,os,subprocess,time
ROOT=Path('/data/yandong.wang/workspace/fore/v2/runs/20261020_eae')
R=ROOT/'training/craft_20261102_gpu_recovery/runtime'
HERE=Path(__file__).resolve().parent

def read(path):
 try:return json.loads(path.read_text())
 except (FileNotFoundError,json.JSONDecodeError):return {}

def proc(pid):
 try:
  p=Path('/proc')/str(pid);s=(p/'stat').read_text().rsplit(')',1)[1].split()
  status=(p/'status').read_text();rss=next((x for x in status.splitlines() if x.startswith('VmRSS:')),None)
  return dict(pid=pid,state=s[0],start_ticks=int(s[19]),user_ticks=int(s[11]),sys_ticks=int(s[12]),rss=rss,wchan=(p/'wchan').read_text())
 except OSError:return None

start=time.monotonic();previous=None;last_save=0
while time.monotonic()-start<45*60:
 now=datetime.datetime.now(datetime.timezone.utc);cur=read(R/'CURRENT.json');sup=read(R/'SUPERVISOR.json');jobs={}
 for directory in sorted((R/'jobs').glob('*')):
  jobs[directory.name]={k:read(directory/(k+'.json')) for k in ['STEP','TERMINAL','EXIT','TRAINER_PID'] if (directory/(k+'.json')).exists()}
  jobs[directory.name]['nonfinite']={p.name:read(p) for p in directory.glob('NONFINITE*.json')}
 log=Path(cur['log']) if cur.get('log') else None
 tail=''
 if log and log.exists():
  with log.open('rb') as f:
   f.seek(max(0,log.stat().st_size-8000));tail=f.read().replace(b'\0',b'').decode(errors='replace')
 procs={j:v.get('TRAINER_PID',{}).get('pid') for j,v in jobs.items()}
 try:gpus=subprocess.check_output(['nvidia-smi','--query-gpu=index,memory.used,utilization.gpu','--format=csv,noheader,nounits'],text=True,timeout=15)
 except Exception as ex:gpus=repr(ex)
 snapshot=dict(utc=now.isoformat(),elapsed_s=time.monotonic()-start,current=cur,supervisor=sup,jobs=jobs,processes={j:proc(p) for j,p in procs.items() if p},gpu=gpus,log_tail=tail)
 signature=(cur.get('phase'),tuple((j,v.get('STEP',{}).get('step'),v.get('TERMINAL',{}).get('status'),tuple(v['nonfinite'])) for j,v in jobs.items()))
 event=signature!=previous
 if event or time.monotonic()-last_save>=180:
  path=HERE/(now.strftime('%Y%m%dT%H%M%SZ')+'.json');path.write_text(json.dumps(snapshot,indent=2)+'\n');last_save=time.monotonic()
  print(json.dumps(dict(utc=snapshot['utc'],snapshot=str(path),phase=cur.get('phase'),jobs={j:dict(step=v.get('STEP',{}).get('step'),finite=v.get('STEP',{}).get('finite'),terminal=v.get('TERMINAL',{}).get('status'),nonfinite=list(v['nonfinite'])) for j,v in jobs.items()},tail=tail.splitlines()[-2:],processes=snapshot['processes']),ensure_ascii=False),flush=True)
 previous=signature
 if cur.get('phase')=='NEEDS_ATTENTION' or (cur.get('phase','').startswith('RUNNING_s1') and any(j.startswith('smoke50') and v.get('TERMINAL',{}).get('status')=='COMPLETE' for j,v in jobs.items())):
  print(json.dumps(dict(status='MONITOR_TERMINAL_EVENT',phase=cur.get('phase'),utc=now.isoformat())),flush=True);break
 time.sleep(30)
else:print(json.dumps(dict(status='MONITOR_45MIN_LIMIT',utc=datetime.datetime.now(datetime.timezone.utc).isoformat())),flush=True)
