from diag_common import *
from run_pipeline import pool,eae_launch
import subprocess,time,os,traceback
for _ in range(18):
 if (W/'inputs/blocks_ranking_rgb/episode000/READY.json').exists():break
 time.sleep(10)
else:raise RuntimeError('First labelled scene not ready')
handles=[]
for gpu in pool.c.gpu_snapshot()['idle_gpu_indices']:
 try:handles=pool.gpu_locks(gpu);break
 except BlockingIOError:continue
if not handles:raise RuntimeError('No free GPU for extraction smoke')
try:
 env=dict(eae_launch.clean_environment(),CUDA_VISIBLE_DEVICES=str(gpu),JAX_PLATFORMS='cuda',XLA_PYTHON_CLIENT_PREALLOCATE='false',OPENBLAS_NUM_THREADS='1')
 for model in ['expanded_plain','expanded_bn']:
  root=W/'smoke_features'/model;root.mkdir(parents=True,exist_ok=True)
  with (root/'run.log').open('a') as log:
   c=subprocess.Popen([str(eae_launch.JAX),'-B','-u',str(H/'extract.py'),'--model',model,'--smoke'],env=env,stdout=log,stderr=subprocess.STDOUT,pass_fds=tuple(h.fileno() for h in handles))
   atomic(W/'SMOKE_STATUS.json',dict(status='RUNNING',model=model,gpu=gpu,pid=c.pid,utc=now()))
   code=c.wait()
  if code:raise RuntimeError(f'{model} exit {code}')
  r=read(root/'RESULT.json');assert r['rows']==3 and r['complete'],r
 atomic(W/'SMOKE_STATUS.json',dict(status='PASS',utc=now(),training=False))
except Exception:
 atomic(W/'SMOKE_STATUS.json',dict(status='FAILED',utc=now(),error=traceback.format_exc()));raise
finally:
 for h in handles:h.close()
