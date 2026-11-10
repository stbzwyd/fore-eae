"""Start a single owned CPU supervisor on the current A100; reuse live owner."""
import datetime,fcntl,json,os,socket,subprocess
from pathlib import Path
E=Path(__file__).resolve().parents[2];H=E/'eval/selectivity_20261110/controller.py'
host=socket.gethostname();assert host in ['deepx-a100-40g-'+str(i) for i in (1,2,3)]
N=E/'validation/selectivity_20261110/nodes'/('a100-'+host.rsplit('-',1)[1]);N.mkdir(parents=True,exist_ok=True)
assert (E/'validation/selectivity_20261110/QUEUE_CPU_CHECK.json').is_file()
for p in Path('/proc').iterdir():
 if not p.name.isdigit():continue
 try:a=p.joinpath('cmdline').read_bytes().decode().split('\0');uid=p.stat().st_uid
 except OSError:continue
 if uid==os.getuid() and str(H) in a and '--supervise' in a:
  print(json.dumps({'status':'ALREADY_RUNNING','pid':int(p.name)}));raise SystemExit
handles=[]
for name in ['queue.lock','supervisor.lock']:
 h=(N/name).open('a');fcntl.flock(h,fcntl.LOCK_EX|fcntl.LOCK_NB);handles.append(h)
for h in handles:h.close()
stamp=datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%dT%H%M%SZ')
with (N/('supervisor_start_'+stamp+'.log')).open('x') as log:p=subprocess.Popen(['/usr/bin/python3','-B','-u',str(H),'--supervise'],cwd=E,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
r={'status':'CPU_SUPERVISOR_STARTED','utc':stamp,'pid':p.pid,'host':host,'gpu_process_signals':0};(N/('START_'+stamp+'.json')).write_text(json.dumps(r,indent=2)+'\n');print(json.dumps(r))
