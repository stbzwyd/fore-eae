"""One historical task/server, using the original50-action native loop."""
import argparse,hashlib,json,os,signal,socket,subprocess,sys,time
import deadline
from pathlib import Path
H=Path(__file__).resolve().parent;E=H.parents[1]
sys.path.insert(0,str(E/'eval'));import eae_launch
def read(p):return json.loads(p.read_text())
def atomic(p,d):eae_launch.atomic(p,d)
def main():
 p=argparse.ArgumentParser();p.add_argument('--job',type=Path,required=True);p.add_argument('--gpu',type=int,required=True);p.add_argument('--plan',action='store_true');a=p.parse_args();d=read(a.job)
 if a.plan:print(json.dumps(dict(server=str(H/'serve.py'),worker=str(H/'worker.py'),execute_steps=50,denoise_steps=10,noise_contract=d['noise_contract'],task=d['task'],gpu_started=False)));return
 deadline.check_launch(d)
 fds=tuple(int(x) for x in os.environ.get('CRAFT_LOCK_FDS','').split(',') if x);assert fds,'Durable idle GPU lease required'
 attempt=a.job.parent;runtime=attempt/'official_runtime';runtime.mkdir(exist_ok=True);(runtime/'logs').mkdir(exist_ok=True)
 # The immutable original descriptor identifies all retries; port/runtime do not alter science.
 original=E/'validation/scaleup50_reuse_20261110/descriptors'/(d['name']+'.json')
 d.update(runtime=str(runtime),port=d['port_base']+a.gpu,host=socket.gethostname(),immutable_descriptor_sha256=hashlib.sha256(original.read_bytes()).hexdigest())
 placement_path=E/'validation/scaleup50_reuse_20261110/PAIR_PLACEMENT_20261111.json'
 placement=read(placement_path).get('tasks',{}).get(d['task']) if placement_path.exists() else None
 if placement:
  actual_host='a100-'+socket.gethostname().rsplit('-',1)[1]
  assert d['name'] in placement['jobs'] and actual_host==placement['assigned_host']
  d.update(runtime_assigned_host=actual_host,placement_override=placement,
           placement_override_sha256=hashlib.sha256(placement_path.read_bytes()).hexdigest())
  atomic(runtime/'PLACEMENT_OVERRIDE.json',dict(original_assigned_host=d['assigned_host'],actual_host=actual_host,
        paired_task=d['task'],override=placement,source_descriptor_sha256=d['immutable_descriptor_sha256']))
 runtime_job=runtime/'JOB.json';atomic(runtime_job,d)
 norm=Path(d['checkpoint'])/'assets/fore/robotwin2_clean50x50_official_pi05/norm_stats.json'
 reg=dict(checkpoint=d['checkpoint'],step=9000,norm_stats_sha256=hashlib.sha256(norm.read_bytes()).hexdigest(),descriptor_sha256=d['immutable_descriptor_sha256'])
 atomic(runtime/'official_registration.json',reg);atomic(runtime/'official_launcher_ready.json',dict(ready=True,protocol='historical50_native_execute50',source_contract=d['historical_contract_sha256']))
 env=dict(eae_launch.clean_environment(),FORE_REUSE50_JOB=str(runtime_job));server_env=dict(env,CUDA_VISIBLE_DEVICES=str(a.gpu),JAX_PLATFORMS='cuda',XLA_PYTHON_CLIENT_PREALLOCATE='false')
 sim_env=eae_launch.sim_environment(env,a.gpu);ready=runtime/'server_ready.json';children=[];logs=[]
 def launch(name,cmd,child_env):
  log=(runtime/'logs'/(name+'.log')).open('a');logs.append(log);child=subprocess.Popen(cmd,env=child_env,cwd=E,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,pass_fds=fds);children.append(child);return child
 def stop(*_):raise InterruptedError('Owned historical50 launcher stopped')
 signal.signal(signal.SIGTERM,stop);signal.signal(signal.SIGINT,stop)
 try:
  server=launch('policy',[str(eae_launch.JAX),'-B','-u',str(H/'serve.py'),'--checkpoint',d['checkpoint'],'--port',str(d['port']),'--ready',str(ready)],server_env)
  born=time.monotonic()
  while not ready.exists():
   if server.poll() is not None:raise RuntimeError(f'Policy failed rc={server.returncode}; log={runtime / "logs/policy.log"}: '+(runtime/'logs/policy.log').read_text(errors='replace')[-4000:])
   if time.monotonic()-born>3600:raise TimeoutError('Policy load exceeded one hour')
   time.sleep(5)
  worker=launch('worker',[str(eae_launch.SIM),'-B','-u',str(H/'worker.py'),'--stage','all','--shard','0','--port',str(d['port'])],sim_env)
  while worker.poll() is None:
   summarize(d)
   if server.poll() is not None:raise RuntimeError('Policy server exited during evaluation')
   time.sleep(10)
  if worker.returncode:raise RuntimeError(f'Native worker failed rc={worker.returncode}; log={runtime / "logs/worker.log"}: '+(runtime/'logs/worker.log').read_text(errors='replace')[-4000:])
  assert summarize(d)['valid_complete'],'Worker exited before20 complete results'
 finally:
  for child in reversed(children):
   if child.poll() is None:
    child.terminate()
    try:child.wait(timeout=15)
    except subprocess.TimeoutExpired:child.kill();child.wait()
  for log in logs:log.close()
def summarize(d):
 root=Path(d['out']);rows=[]
 for ep in range(20):
  p=root/'episodes'/d['task']/f'episode{ep:03d}'/'result.json'
  if p.exists():
   r=read(p);assert r['complete'] and r['checkpoint']==d['checkpoint'] and r['execute_steps']==50 and r['registration_sha256']==d['immutable_descriptor_sha256'];rows.append(dict(task=r['task'],episode=ep,seed=r['seed'],success=r['success'],steps=r['steps'],path=str(p)))
 s=dict(valid_complete=len(rows)==20,complete=len(rows)==20,episodes=len(rows),expected=20,successes=sum(r['success'] for r in rows),rows=rows,actual_host=d['host'],model=d['model'],task=d['task'],execute_steps=50,denoise_steps=10,scope='historical50_reuse_not_fresh_test',time=time.time());atomic(root/'summary.json',s);return s
if __name__=='__main__':main()
