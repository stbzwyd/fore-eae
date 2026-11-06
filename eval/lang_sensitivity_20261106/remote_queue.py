"""Only genuine spare H20-4 cards; C evaluation allocations retain priority."""
from pathlib import Path
import json,subprocess,os,socket,fcntl,time,datetime
S=Path('/data/yandong.wang/workspace/fore/h20_shared_20261104');E=Path('/data/yandong.wang/workspace/fore/v2/runs/20261020_eae');L=Path('/home/yandong.wang/a100root')/str(E).lstrip('/');W=S/'validation/lang_sensitivity_20261106';W.mkdir(exist_ok=True,parents=True)
assert socket.gethostname().startswith('dsw-256313-')
with (W/'remote_queue.lock').open('a') as guard:
 fcntl.flock(guard,fcntl.LOCK_EX|fcntl.LOCK_NB)
 for role in ['bn43','C']:
  out=W/role
  if (out/'RESULT.json').exists():continue
  for _ in range(7*24*60):
   panel=json.loads((L/'eval/lang_sensitivity_20261106/PANEL.json').read_text());mapping_file=L/'eval/lang_sensitivity_20261106/INPUT_MAP.json';mapping=json.loads(mapping_file.read_text()) if mapping_file.exists() else {};missing=[s['meta'] for s in panel['samples'] if not (Path(mapping[s['meta']]) if s['meta'] in mapping else Path('/home/yandong.wang/a100root')/s['meta'].lstrip('/')).with_suffix('.npz').exists()]
   if missing:
    (W/'WAIT_INPUTS.json').write_text(json.dumps(dict(role=role,missing=sorted(set(missing)),utc=datetime.datetime.now(datetime.timezone.utc).isoformat()))+'\n');time.sleep(60);continue
   state=json.loads((L/'eval/craft_h20_20261101/runtime/state.json').read_text());c_jobs=[r for n,r in state.get('jobs',{}).items() if n.startswith('sep2x2dev_20261105_c_')]
   if any(r.get('status') not in ['RUNNING','COMPLETE','FAILED'] for r in c_jobs):time.sleep(60);continue
   rows=subprocess.check_output(['nvidia-smi','--query-gpu=index,uuid,memory.used','--format=csv,noheader,nounits'],text=True);busy=set(subprocess.check_output(['nvidia-smi','--query-compute-apps=gpu_uuid','--format=csv,noheader'],text=True).splitlines());lease=None
   for line in rows.splitlines():
    i,u,m=[v.strip() for v in line.split(',')]
    if int(m)>256 or u in busy:continue
    p=S/'validation/gpu_pool_20261104/host_gpu_locks'/socket.gethostname()/f'gpu{i}.lock';p.parent.mkdir(exist_ok=True,parents=True);h=p.open('a')
    try:fcntl.flock(h,fcntl.LOCK_EX|fcntl.LOCK_NB)
    except BlockingIOError:h.close();continue
    if subprocess.check_output(['nvidia-smi','-i',i,'--query-compute-apps=pid','--format=csv,noheader'],text=True).strip():h.close();continue
    lease=h;gpu=i;break
   if not lease:time.sleep(60);continue
   out.mkdir(exist_ok=True,parents=True);env=dict(os.environ,CUDA_VISIBLE_DEVICES=gpu,OMP_NUM_THREADS='4')
   cmd=['bash',str(S/'validation/gpu_pool_20261104/bootstrap/legacy_namespace.sh'),'h20-4','/data/yandong.wang/workspace/shared/envs/openpi-fore-v2/bin/python','-B','-u',str(E/'eval/lang_sensitivity_20261106/probe.py'),'--role',role,'--out',str(out)]
   with (out/'probe.log').open('ab') as log:p=subprocess.Popen(cmd,env=env,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,pass_fds=(lease.fileno(),))
   (W/'CURRENT.json').write_text(json.dumps(dict(role=role,gpu=gpu,pid=p.pid))+'\n');code=p.wait();(out/'EXIT.json').write_text(json.dumps(dict(returncode=code))+'\n');lease.close();break
