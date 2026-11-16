import argparse,json,os,subprocess,sys
from pathlib import Path
H=Path(__file__).resolve().parent;E=H.parents[1]
sys.path.insert(0,str(E/'eval'));import eae_launch
p=argparse.ArgumentParser();p.add_argument('--job',type=Path,required=True);p.add_argument('--gpu',type=int,required=True);a=p.parse_args();d=json.loads(a.job.read_text())
fds=tuple(int(x) for x in os.environ.get('CRAFT_LOCK_FDS','').split(',') if x);assert fds,'GPU lease required'
base=eae_launch.clean_environment()
if d['kind']=='collect':
 env=eae_launch.sim_environment(base,a.gpu);cmd=[str(eae_launch.SIM),'-B','-u',str(H/'collect.py'),'--task',d['task']]
else:
 env=dict(base,CUDA_VISIBLE_DEVICES=str(a.gpu),JAX_PLATFORMS='cuda',XLA_PYTHON_CLIENT_PREALLOCATE='false');cmd=[str(eae_launch.JAX),'-B','-u',str(H/'probe.py'),'--model',d['model']]
sys.exit(subprocess.run(cmd,env=env,cwd=E,pass_fds=fds).returncode)
