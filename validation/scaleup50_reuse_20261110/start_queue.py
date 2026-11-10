"""Start only the absent historical50 CPU supervisor on this A100."""
import datetime,fcntl,json,os,socket,subprocess
from pathlib import Path
E=Path(__file__).resolve().parents[2];H=E/'eval/scaleup50_reuse_20261110/controller.py';host=socket.gethostname()
assert host in ['deepx-a100-40g-'+str(i) for i in (1,2,3)];N=E/'validation/scaleup50_reuse_20261110/nodes'/('a100-'+host.rsplit('-',1)[1]);N.mkdir(parents=True,exist_ok=True)
assert json.loads((N.parents[1]/'CPU_CHECK.json').read_text())['status']=='PASS'
for p in Path('/proc').iterdir():
 if not p.name.isdigit():continue
 try:argv=p.joinpath('cmdline').read_bytes().decode().split('\0');uid=p.stat().st_uid
 except OSError:continue
 if uid==os.getuid() and str(H) in argv and '--supervise' in argv:print(json.dumps({'status':'ALREADY_RUNNING','pid':int(p.name)}));raise SystemExit
locks=[]
for name in ['queue.lock','supervisor.lock']:
 f=(N/name).open('a');fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB);locks.append(f)
for f in locks:f.close()
stamp=datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%dT%H%M%SZ')
with (N/('supervisor_start_'+stamp+'.log')).open('x') as log:p=subprocess.Popen(['/usr/bin/python3','-B','-u',str(H),'--supervise'],cwd=E,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
r={'status':'CPU_SUPERVISOR_STARTED','utc':stamp,'pid':p.pid,'host':host,'gpu_process_signals':0};(N/('START_'+stamp+'.json')).write_text(json.dumps(r,indent=2)+'\n');print(json.dumps(r))
