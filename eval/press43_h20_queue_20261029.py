"""Finite press43 three-job cohort, standard protocols and shared GPU locks1-7."""
import inspect,textwrap
from pathlib import Path
import round2_h20_queue_20261029 as r
from press43_eval_launch_20261029 import EXP,JOBS,method
FILE=Path(__file__).resolve();ROOT=FILE.parents[1];HERE=ROOT/'validation/press43_eval_20261029';base=r.base;pool=r.pool
r.FILE=FILE;r.HERE=HERE;base.HERE=HERE;base.__file__=str(FILE)
scope=dict(base.recovery.__dict__);src=inspect.getsource(base.recovery.Recovery.checkpoint_ready).replace("'validation/recovery_20261026/checkpoints'","'validation/press43_handoff_20261029/checkpoints'");exec(compile(textwrap.dedent(src),'<press43_full_sha_ready>', 'exec'),scope);ready_view=scope['checkpoint_ready']
def manifest():
 jobs=[]
 for name,(kind,rep) in JOBS.items():
  j=pool.make_job(name,'e0' if kind=='step' else 'e1',ROOT/'checkpoints/pi05_aloha_full_base'/EXP/'5000',rep=rep,priority=0 if kind=='step' else 1,exp=EXP,service='plain',guidance_scale=1.,port_base=62200+20*len(jobs));j.update(gpus=3,min_gpus=1);jobs.append(j)
 files=[FILE,FILE.with_name('press43_eval_launch_20261029.py'),FILE.with_name('step_eval_noise_rep_20261028.py'),FILE.with_name('step_noise_replicates_20261028.py')]
 return dict(protocol='authorized_press43_same_seed_matched_20261029',expected_host=base.HOST,jobs=jobs,allowed_gpus=list(range(1,8)),variant_gpu0_excluded=True,source_plans={str(p):pool.sha(p) for p in files},analysis='Each E0 rep paired with existing push43 same noise; reps are not training seeds; report each seed and pooled original-step/whole, retain press42 -6.25pp')
def command(job,assigned,attempt):
 if 0 in assigned['gpus']:raise ValueError('GPU0 reserved')
 argv,env,out=base._build_command(job,assigned,attempt);argv=[argv[0],str(FILE.with_name('press43_eval_launch_20261029.py')),'--mode','run']+argv[3:];argv[argv.index('--port-base')+1]=str(job['port_base']);return argv,env,out
def result(job,assignment=None):
 proof=base._result_check(job,assignment)
 if pool.read(ROOT/'eval/results'/job['name']/'METHOD_SPEC.json')!=method(job['name']):raise pool.old.Review('Press43 method identity differs')
 if job['rep']==1:
  files=list((ROOT/'eval/results'/job['name']).glob('NOISE_REPLICATE_shard*.json'))
  if not files or any(pool.read(p,{}).get('replicate')!=1 or pool.read(p,{}).get('namespace')!=20261028 for p in files):raise pool.old.Review('Actual independent noise proof missing')
 return proof
base.build_manifest=manifest;base.build_command=command;base.result_check=result;base.checkpoint_ready=lambda job:ready_view(None,job)
if __name__=='__main__':
 import sys
 if '--supervise' in sys.argv:raise SystemExit(r.supervise())
 raise SystemExit(base.main())
