"""Finite new-round H204 evaluation, always excluding variant-reserved GPU0."""
import argparse,fcntl,hashlib,importlib.util,inspect,json,os,socket,subprocess,sys,textwrap,time
from pathlib import Path
FILE=Path(__file__).resolve();ROOT=FILE.parents[1];HERE=ROOT/'validation/round2_eval_20261029'
SUPPORT=FILE.parent/'exploration_support_20261027';sys.path.insert(0,str(SUPPORT))
spec=importlib.util.spec_from_file_location('h20_pool',SUPPORT/'h20_pool_v2.py');pool=importlib.util.module_from_spec(spec);sys.modules['h20_pool']=pool;spec.loader.exec_module(pool)
import exploration_h20_queue_20261027 as base
from round2_eval_launch_20261029 import CASES,method,server_ready
base.HERE=HERE;base.__file__=str(FILE)
scope=dict(base.recovery.__dict__);src=inspect.getsource(base.recovery.Recovery.checkpoint_ready).replace("'validation/recovery_20261026/checkpoints'","'validation/round2_handoff_20261029/checkpoints'");exec(compile(textwrap.dedent(src),'<round2_ready_receipt>', 'exec'),scope);ready_view=scope['checkpoint_ready']
native_physical=base.physical_gpus

def physical():return [x for x in native_physical() if x['index'] in range(1,8)]
def ready(job):
 if not server_ready(job['case']):return False
 return ready_view(None,job)
def manifest():
 jobs=[]
 for case,(exp,service,scale) in CASES.items():
  for kind,priority in [('e0',0),('e1',1)]:
   j=pool.make_job(kind+'_round220261029_'+case,kind,ROOT/'checkpoints/pi05_aloha_full_base'/exp/'5000',rep=0,priority=priority,exp=exp,case=case,service=service,guidance_scale=scale,port_base=61000+30*len(jobs));j.update(gpus=3,min_gpus=1);jobs.append(j)
 return dict(protocol='round2_s42_finite_E0_E1_20261029',expected_host=base.HOST,jobs=jobs,allowed_gpus=list(range(1,8)),variant_gpu0_excluded=True,source_plans={str(FILE):pool.sha(FILE),str(FILE.with_name('round2_eval_launch_20261029.py')):pool.sha(FILE.with_name('round2_eval_launch_20261029.py'))})
def command(job,assigned,attempt):
 if 0 in assigned['gpus']:raise ValueError('GPU0 belongs to variant evaluation')
 argv,env,out=base._build_command(job,assigned,attempt)
 argv=[argv[0],str(FILE.with_name('round2_eval_launch_20261029.py')),'--mode','run','--case',job['case']]+argv[3:]
 argv[argv.index('--port-base')+1]=str(job['port_base']);return argv,env,out
def result(job,assignment=None):
 proof=base._result_check(job,assignment)
 if pool.read(ROOT/'eval/results'/job['name']/'METHOD_SPEC.json')!=method(job['case']):raise pool.old.Review('Method/noise/service proof differs')
 return proof
original_pending=base.ExplicitPool.pending
class FinitePool(base.ExplicitPool):
 def tick(self):
  super().tick()
  if self.jobs and all(self.state(j['name']).get('status') in pool.FINISHED for j in self.jobs.values()):
   pool.atomic(HERE/'COMPLETE.json',dict(status='COMPLETE',utc=pool.now(),jobs={j['name']:self.state(j['name']) for j in self.jobs.values()}));raise SystemExit(0)
base.build_manifest=manifest;base.ExplicitPool=FinitePool;base.checkpoint_ready=ready;base.build_command=command;base.result_check=result;base.physical_gpus=physical
original_worker=base.worker
def worker(path):
 if 0 in pool.read(path)['gpus']:raise ValueError('GPU0 excluded')
 return original_worker(path)
base.worker=worker

def supervise():
 HERE.mkdir(parents=True,exist_ok=True)
 with (HERE/'keeper.lock').open('a') as lock:
  fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB);cmd=[sys.executable,'-B','-u',str(FILE),'--run'];restarts=0;child=None;deadline=time.monotonic()+36*3600
  while time.monotonic()<deadline:
   if (HERE/'COMPLETE.json').exists():return 0
   if child is None or child.poll() is not None:
    if child:restarts+=1
    if restarts>3:pool.atomic(HERE/'keeper.json',dict(status='FAILED_RESTART_LIMIT',utc=pool.now()));return 4
    with (HERE/('controller_'+str(time.time_ns())+'.log')).open('x') as log:child=subprocess.Popen(cmd,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
   pool.atomic(HERE/'keeper.json',dict(status='RUNNING',pid=os.getpid(),child=pool.identity(child.pid),restarts=restarts,utc=pool.now()));time.sleep(15)
  return 5
if __name__=='__main__':
 if '--supervise' in sys.argv:raise SystemExit(supervise())
 raise SystemExit(base.main())
