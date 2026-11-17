"""One finite inference-only diagnostic chain, shared lock, genuine idle GPUs only."""
from diag_common import *
import argparse,fcntl,importlib.util,os,socket,subprocess,sys,time,traceback
sys.path.insert(0,str(E/'eval'));import eae_launch
spec=importlib.util.spec_from_file_location('gpu_leases',E/'eval/coverage_20261109/controller.py');pool=importlib.util.module_from_spec(spec);spec.loader.exec_module(pool)

def run():
 W.mkdir(parents=True,exist_ok=True)
 with (W/'pipeline.lock').open('a') as lock:
  fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
  stages=[(f'labels_{t}','sim',[str(H/'collect_labels.py'),'--task',t]) for t in TASKS]+[(f'features_{m}','jax',[str(H/'extract.py'),'--model',m]) for m in ['expanded_plain','expanded_bn']]+[('linear_fit','cpu',[str(H/'fit_linear.py')])]
  deadline=time.monotonic()+48*3600
  for name,kind,command in stages:
   root=W/'stages'/name;root.mkdir(parents=True,exist_ok=True)
   if (root/'COMPLETE.json').exists():continue
   handles=[];gpu=None
   while kind!='cpu' and time.monotonic()<deadline:
    for g in pool.c.gpu_snapshot()['idle_gpu_indices'] if pool.admission.allow_new_work() else []:
     try:handles=pool.gpu_locks(g);gpu=g;break
     except BlockingIOError:continue
    if handles:break
    atomic(W/'STATUS.json',dict(status='WAIT_GPU',host=socket.gethostname(),stage=name,utc=now(),pid=os.getpid(),training=False));time.sleep(30)
   if kind!='cpu' and not handles:
    atomic(W/'STATUS.json',dict(status='WAIT_EXPIRED',stage=name,utc=now()));return
   base=eae_launch.clean_environment();base.update(OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1')
   env=eae_launch.sim_environment(base,gpu) if kind=='sim' else dict(base,CUDA_VISIBLE_DEVICES='' if gpu is None else str(gpu),JAX_PLATFORMS='cpu' if gpu is None else 'cuda',XLA_PYTHON_CLIENT_PREALLOCATE='false')
   py=eae_launch.SIM if kind=='sim' else eae_launch.JAX
   logpath=root/f'run_{time.time_ns()}.log'
   try:
    with logpath.open('w') as log:
     child=subprocess.Popen([str(py),'-B','-u',*command],env=env,cwd=E,stdout=log,stderr=subprocess.STDOUT,stdin=subprocess.DEVNULL,pass_fds=tuple(x.fileno() for x in handles))
     atomic(W/'STATUS.json',dict(status='RUNNING',stage=name,host=socket.gethostname(),gpu=gpu,pid=os.getpid(),child_pid=child.pid,utc=now(),training=False,log=str(logpath)))
     code=child.wait()
    if code:raise RuntimeError(f'{name} exit {code}; {logpath}')
    # A collector can record per-scene errors while exiting successfully.
    if kind=='sim':
     receipt=read(W/'inputs'/name.removeprefix('labels_')/'COMPLETE.json')
     if receipt['ready']==0:raise RuntimeError(f'No valid labelled scenes: {receipt}')
    if kind=='jax' and read(W/'features'/name.removeprefix('features_')/'RESULT.json')['rows']==0:raise RuntimeError('No features produced')
    atomic(root/'COMPLETE.json',dict(utc=now(),exit_code=code,log=str(logpath)))
   except Exception:
    atomic(W/'STATUS.json',dict(status='FAILED_NEEDS_REPAIR',stage=name,utc=now(),error=traceback.format_exc(),training=False));raise
   finally:
    for h in handles:h.close()
  atomic(W/'STATUS.json',dict(status='COMPLETE',utc=now(),training=False,report=str(W/'LINEAR_REPORT.json')))
if __name__=='__main__':run()
