import json,os,subprocess,socket,datetime
from pathlib import Path
E=Path(__file__).resolve().parents[3];H=E/'validation/closed_loop_20261110/core160_parallel_20261111';W=H.parent
host='a100-'+socket.gethostname().rsplit('-',1)[1]
rows=[]
for p in Path('/proc').iterdir():
 if not p.name.isdigit():continue
 try:
  args=(p/'cmdline').read_bytes().decode().split('\0');st=(p/'stat').read_text().split(') ',1)[1].split()
  if any(('closed1110_nocf_20261110_bn_s42__core160_r0' in a or a==str(E/'eval/closed_loop_20261110/controller.py')) for a in args):rows.append(dict(pid=int(p.name),ppid=int(st[1]),start_ticks=int(st[19]),uid=p.stat().st_uid,state=st[0],argv=args))
 except (OSError,UnicodeError,IndexError):pass
read=lambda p:json.loads(p.read_text()) if p.exists() else None
jobs=[]
for j in read(H/'MANIFEST.json')['jobs']:
 d=read(Path(j['descriptor']));out=Path(d['out']);jobs.append(dict(name=j['name'],assigned_host=j['assigned_host'],STARTED=read(W/'jobs'/j['name']/'attempt0/STARTED.json'),EXIT=read(W/'jobs'/j['name']/'attempt0/EXIT.json'),worker=read(out/'worker0.json'),summary=read(out/'summary.json'),result_count=sum(1 for p in out.glob('*/episode*/result.json'))))
r=dict(utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),host=host,processes=rows,gpus=subprocess.check_output(['nvidia-smi','--query-gpu=index,uuid,memory.used,utilization.gpu','--format=csv,noheader'],text=True),gpu_processes=subprocess.check_output(['nvidia-smi','--query-compute-apps=gpu_uuid,pid,used_memory','--format=csv,noheader'],text=True),jobs=jobs,handoff=read(H/'HANDOFF.json'),handoff_error=read(H/'HANDOFF_ERROR.json'),parent_summary=read(Path(read(H/'PLAN.json')['parent']['summary'])),controller=read(W/'nodes'/host/'CURRENT.json'))
p=E/'validation/experiment_freeze_20261111/live_verify_0658'/('CORE_'+host+'.json');p.write_text(json.dumps(r,indent=2)+'\n');print(json.dumps({k:r[k] for k in ('utc','host','gpus','gpu_processes')}))
