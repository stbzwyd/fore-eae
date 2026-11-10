"""Single-process offline probe with durable leases and separate retry outputs."""
import argparse,hashlib,json,os,socket,subprocess,sys
from pathlib import Path
H=Path(__file__).resolve().parent;E=H.parents[1]
sys.path.insert(0,str(E/'eval'));import eae_launch
def main():
 p=argparse.ArgumentParser();p.add_argument('--job',type=Path,required=True);p.add_argument('--gpu',type=int,required=True);p.add_argument('--plan',action='store_true');a=p.parse_args()
 d=json.loads(a.job.read_text());assert hashlib.sha256(Path(d['panel']).read_bytes()).hexdigest()==d['panel_sha256']
 out=Path(d['out'])/a.job.parent.name;command=[str(eae_launch.JAX),'-B',str(H/'probe.py'),'--role',d['role'],'--out',str(out)]
 if a.plan:print(json.dumps(dict(command=command,summary=d['summary'],gpu_started=False)));return
 assert a.job.parent.name.startswith('attempt'),'Only run through the durable queue'
 env=dict(eae_launch.clean_environment(),CUDA_VISIBLE_DEVICES=str(a.gpu),JAX_PLATFORMS='cuda',XLA_PYTHON_CLIENT_PREALLOCATE='false')
 fds=tuple(int(v) for v in env.get('CRAFT_LOCK_FDS','').split(',') if v)
 assert fds,'A durable idle-GPU lease is required'
 result=subprocess.run(command,env=env,cwd=E,pass_fds=fds)
 if result.returncode:raise SystemExit(result.returncode)
 data=json.loads((out/'RESULT.json').read_text())
 assert data['status']=='COMPLETE_CORE_PROXY_ONLY' and data['role']==d['role']
 assert data['panel_sha256']==d['panel_sha256'] and data['checkpoint']==d['checkpoint']
 summary=dict(data,valid_complete=True,hostname=socket.gethostname(),gpu=a.gpu,result=str(out/'RESULT.json'),
  progress=str(out/'PROGRESS.json'),scope='CORE_STEP_BOUNDARY_PROXY_ONLY_NOT_HELD8_NOT_BEHAVIOR')
 target=Path(d['summary']);target.parent.mkdir(parents=True,exist_ok=True)
 if target.exists():raise FileExistsError('Completed summary already retained')
 target.write_text(json.dumps(summary,indent=2)+'\n')
if __name__=='__main__':main()
