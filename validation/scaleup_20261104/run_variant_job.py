"""One finite variant task/model using existing server and exact r4 worker."""
import argparse,json,os,signal,subprocess,sys,time
from pathlib import Path
HERE=Path(__file__).resolve().parent;E=HERE.parents[1];sys.path.insert(0,str(E/'eval'))
import eae_launch
from g4_keeper import identity,signal_exact

def main():
 p=argparse.ArgumentParser();p.add_argument('--manifest',type=Path,required=True);p.add_argument('--output-root',type=Path,required=True);p.add_argument('--phase',choices=['expert','policy'],required=True);p.add_argument('--model',default='expert');p.add_argument('--gpu',type=int,required=True);p.add_argument('--port',type=int,required=True);a=p.parse_args();a.output_root.mkdir(parents=True,exist_ok=True);spec=json.loads(a.manifest.read_text());fds=tuple(int(x)for x in os.environ.get('CRAFT_LOCK_FDS','').split(',')if x);server=None;server_log=None
 env=dict(eae_launch.clean_environment(),OMP_NUM_THREADS='8');sim=eae_launch.sim_environment(env,a.gpu)
 command=[str(eae_launch.SIM),'-B','-u',str(HERE/'variant_worker.py'),'--manifest',str(a.manifest),'--output-root',str(a.output_root),'--phase',a.phase,'--model',a.model]
 try:
  if a.phase=='policy':
   model=spec['models'][a.model];stamp=str(time.time_ns());ready=a.output_root/(a.model+'_'+stamp+'_READY.json');log=a.output_root/(a.model+'_'+stamp+'_server.log');server_log=log.open('x');scale=model.get('service')=='scale';script=E/'training/scaleup_20261104/serve_scale.py' if scale else E/'eval/craft_h20_20261101'/('serve_craft_isolated.py' if model.get('service')=='craft' else 'serve_fm_isolated.py')
   serve=[str(eae_launch.JAX),'-B','-u',str(script),'--checkpoint',model['checkpoint'],'--variant','check','--port',str(a.port),'--ready',str(ready)]
   if scale:serve+=['--interface',model['interface']]
   server=subprocess.Popen(serve,stdout=server_log,stderr=subprocess.STDOUT,stdin=subprocess.DEVNULL,env=dict(env,CUDA_VISIBLE_DEVICES=str(a.gpu),JAX_PLATFORMS='cuda',XLA_PYTHON_CLIENT_PREALLOCATE='false'),pass_fds=fds);pinned=identity(server.pid);deadline=time.monotonic()+3600
   (a.output_root/(a.model+'_SERVER_PID.json')).write_text(json.dumps(pinned,indent=2))
   while not ready.exists():
    if server.poll()is not None:raise RuntimeError('Server initialization failed: '+log.read_text(errors='replace')[-12000:])
    if time.monotonic()>deadline:raise TimeoutError('Server initialization timeout')
    time.sleep(5)
   command+=['--port',str(a.port)]
  child=subprocess.Popen(command,env=sim,pass_fds=fds);rc=child.wait()
  summary=a.output_root/'validation/craft_variant_r4_20261101'/a.model/'summary.json'
  if rc or not summary.exists() or not json.loads(summary.read_text()).get('valid_complete'):raise RuntimeError('Variant technical incomplete; preserve results: '+str(summary))
 finally:
  if server and server.poll()is None:signal_exact(pinned,signal.SIGTERM);server.wait(timeout=60)
  if server_log:server_log.close()
if __name__=='__main__':main()
