"""Wait for physical canonical input copies, then run the previously approved FM arm."""
from pathlib import Path
import datetime,fcntl,json,os,subprocess,time
E=Path(__file__).resolve().parents[2];H=Path(__file__).resolve().parent;S=Path('/data/yandong.wang/workspace/fore/h20_shared_20261104');W=S/'validation/scaleup_recovery_20261108';W.mkdir(exist_ok=True,parents=True)
def put(p,v):
 p.parent.mkdir(exist_ok=True,parents=True);t=p.with_suffix('.partial');t.write_text(json.dumps(v,indent=2)+'\n');t.replace(p)
def main():
 with (W/'fm_resume.lock').open('a') as lock:
  fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
  while not (W/'INPUTS_READY.json').exists():
   state=dict(phase='WAIT_CANONICAL_INPUTS',utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),physical_copy_journal=str(W/'INPUTS_CURRENT.json'))
   put(H/'runtime/arms/fm/CURRENT.json',state);put(W/'FM_WAIT.json',state);time.sleep(20)
  env=dict(os.environ,JAX_PLATFORMS='cpu',CUDA_VISIBLE_DEVICES='',OPENBLAS_NUM_THREADS='1',PYTHONDONTWRITEBYTECODE='1')
  with (W/'fm_cpu_inspect.log').open('a') as log:r=subprocess.run(['/data/yandong.wang/workspace/shared/envs/openpi-fore-v2/bin/python','-B',str(H/'launch.py'),'--arm','fm','--stage','s1','--mode','inspect'],env=env,stdout=log,stderr=subprocess.STDOUT)
  if r.returncode:put(W/'NEEDS_ATTENTION.json',dict(reason='CPU recipe construction failed',returncode=r.returncode));return
  with (W/'fm_restarted.log').open('a') as log:p=subprocess.Popen(['python3','-B','-u',str(H/'finite_queue.py'),'--arm','fm','--supervise'],stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
  put(W/'FM_RESTARTED.json',dict(pid=p.pid,utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),recipe_unchanged=True))
if __name__=='__main__':main()
