"""Additional finite bridge-v2 rep1 job; GPU0 remains reserved to task variants."""
from pathlib import Path
import round2_h20_queue_20261029 as r
from round2_noise_eval_launch_20261029 import NAME,method
FILE=Path(__file__).resolve();ROOT=FILE.parents[1];HERE=ROOT/'validation/round2_noise_eval_20261029';base=r.base;pool=r.pool
r.FILE=FILE;r.HERE=HERE;base.HERE=HERE;base.__file__=str(FILE)
def manifest():
 exp=r.CASES['bridgepos'][0]
 j=pool.make_job(NAME,'e0',ROOT/'checkpoints/pi05_aloha_full_base'/exp/'5000',rep=1,priority=2,exp=exp,case='bridgepos',service='bridgepos',guidance_scale=1.,port_base=61900)
 j.update(gpus=3,min_gpus=1)
 files=[FILE,FILE.with_name('round2_noise_eval_launch_20261029.py'),FILE.with_name('step_eval_noise_rep_20261028.py'),FILE.with_name('step_noise_replicates_20261028.py')]
 return dict(protocol='bridge_v2_matched_independent_noise_rep1_20261029',expected_host=base.HOST,jobs=[j],allowed_gpus=list(range(1,8)),variant_gpu0_excluded=True,source_plans={str(p):pool.sha(p) for p in files},baseline_rep1=method()['baseline_rep1'],analysis='Preserve rep0; report paired results per noise replicate; repetitions are not training seeds')
def command(job,assigned,attempt):
 if 0 in assigned['gpus']:raise ValueError('GPU0 reserved')
 argv,env,out=base._build_command(job,assigned,attempt)
 argv=[argv[0],str(FILE.with_name('round2_noise_eval_launch_20261029.py')),'--mode','run']+argv[3:]
 argv[argv.index('--port-base')+1]=str(job['port_base'])
 return argv,env,out
def result(job,assignment=None):
 proof=base._result_check(job,assignment)
 if pool.read(ROOT/'eval/results'/NAME/'METHOD_SPEC.json')!=method():raise pool.old.Review('Rep1 method identity differs')
 files=list((ROOT/'eval/results'/NAME).glob('NOISE_REPLICATE_shard*.json'))
 if not files or any(pool.read(p,{}).get('replicate')!=1 or pool.read(p,{}).get('namespace')!=20261028 for p in files):raise pool.old.Review('Actual independent noise proof missing')
 return proof
base.build_manifest=manifest;base.build_command=command;base.result_check=result
if __name__=='__main__':
 import sys
 if '--supervise' in sys.argv:raise SystemExit(r.supervise())
 raise SystemExit(base.main())
