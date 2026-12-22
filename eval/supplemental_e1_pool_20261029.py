"""Finite four-job H204 pool: independent E1 noise and exec10, GPU0 excluded."""
import fcntl
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import time

FILE=Path(__file__).resolve();ROOT=FILE.parents[1];HERE=ROOT/'validation/supplemental_e1_20261029'
SUPPORT=FILE.parent/'exploration_support_20261027';sys.path.insert(0,str(SUPPORT))
spec=importlib.util.spec_from_file_location('h20_pool',SUPPORT/'h20_pool_v2.py')
pool=importlib.util.module_from_spec(spec);sys.modules['h20_pool']=pool;spec.loader.exec_module(pool)
import exploration_h20_queue_20261027 as base
from supplemental_e1_launch_20261029 import CASES,method
base.HERE=HERE;base.__file__=str(FILE)
native_physical=base.physical_gpus

def physical():return [r for r in native_physical() if r['index'] in range(1,8)]
def ready(job):
    case=CASES[job['case']];oldroot=ROOT/'eval/results'/case['baseline']
    oldspec=pool.read(oldroot/'spec.json',{});summary=pool.read(oldroot/'summary.json',{})
    if not summary.get('complete') or summary.get('episodes')!=160:return False
    if oldspec.get('checkpoint')!=job['checkpoint'] or oldspec.get('execute')!=25 or oldspec.get('replicate',0)!=0:
        raise ValueError('Original completed baseline checkpoint/protocol differs')
    checkpoint=Path(job['checkpoint'])
    return all((checkpoint/p).is_file() for p in ['params/_METADATA','params/manifest.ocdbt']) and (checkpoint/'assets').is_dir()

def manifest():
    jobs=[];baselines={}
    for case,row in CASES.items():
        old=ROOT/'eval/results'/row['baseline']
        baseline=pool.read(old/'spec.json');summary=pool.read(old/'summary.json')
        if not baseline or not summary.get('complete'):raise ValueError('Completed baseline is required: '+case)
        checkpoint=ROOT/'checkpoints/pi05_aloha_full_base'/row['exp']/'5000'
        if baseline['checkpoint']!=str(checkpoint):raise ValueError('Do not use old H203 cohort')
        j=pool.make_job('e1_supp20261029_'+case,'e1x10' if row['execute']==10 else 'e1',checkpoint,
            rep=row['rep'],priority=0,exp=row['exp'],case=case,service=row['service'],port_base=58000+30*len(jobs))
        j.update(gpus=2,min_gpus=1);jobs.append(j)
        baselines[case]=dict(spec=str(old/'spec.json'),spec_sha256=pool.sha(old/'spec.json'),summary_sha256=pool.sha(old/'summary.json'))
    files=[FILE,FILE.with_name('supplemental_e1_launch_20261029.py'),FILE.with_name('supplemental_e1_worker_20261029.py'),
        FILE.with_name('supplemental_e1_report_20261029.py'),FILE.with_name('eae_run.py'),FILE.with_name('eae_launch.py'),FILE.with_name('explore_e1_bridge_serve_20261027.py')]
    return dict(protocol='four_authorized_E1_supplements_20261029',expected_host=base.HOST,jobs=jobs,
        allowed_gpus=list(range(1,8)),variant_gpu0_excluded=True,baselines=baselines,
        source_plans={str(f):pool.sha(f) for f in files},report_plan=[
            'FM s42/s43 E1 rep0-vs-rep1 paired scene noise reference',
            'Each s42 model exec25-vs-exec10 same checkpoint paired success/calls',
            'FM-vs-bridge at exec10 matched160; inference call multiplier and physical budget separate'])

def command(job,assigned,attempt):
    if 0 in assigned['gpus']:raise ValueError('GPU0 belongs to variant')
    argv,env,out=base._build_command(job,assigned,attempt)
    argv=[argv[0],str(FILE.with_name('supplemental_e1_launch_20261029.py')),'--mode','run','--case',job['case']]+argv[3:]
    argv[argv.index('--port-base')+1]=str(job['port_base'])
    return argv,env,out

def result(job,assignment=None):
    proof=base._result_check(job,assignment)
    root=ROOT/'eval/results'/job['name'];case=CASES[job['case']]
    if pool.read(root/'METHOD_SPEC.json')!=method(job['case']):raise pool.old.Review('Method provenance differs')
    audits=list(root.glob('NOISE_AUDIT_shard*.json'))
    if not audits or any(pool.read(p,{}).get('status')!='COMPLETE' or pool.read(p,{}).get('replicate')!=case['rep'] for p in audits):
        raise pool.old.Review('Actual E1 noise replicate audit missing')
    servers=list(root.glob('server*_ready.json'))
    if not servers or any(pool.read(p,{}).get('metadata',{}).get('denoise_steps')!=10 or
        pool.read(p,{}).get('metadata',{}).get('horizon')!=50 for p in servers):raise pool.old.Review('Actual server sampler metadata differs')
    old=ROOT/'eval/results'/case['baseline']
    for p in root.glob('*/episode*/result.json'):
        a=pool.read(p);b=pool.read(old/p.relative_to(root))
        if any(a.get(k)!=b.get(k) for k in ['task','episode','seed','language','step_limit','checkpoint']):
            raise pool.old.Review('Baseline scene/physical budget/checkpoint identity differs')
    return proof

original_pending=base.ExplicitPool.pending
class FinitePool(base.ExplicitPool):
    def pending(self):
        waiting=original_pending(self)
        higher=ROOT/'validation/round2_eval_20261029'
        for j in pool.read(higher/'manifest.json',{}).get('jobs',[]):
            st=pool.read(higher/'state'/(pool.slug(j['name'])+'.json'),{})
            cp=Path(j['checkpoint'])
            promoted=pool.read(ROOT/'validation/round2_handoff_20261029/checkpoints'/(j['exp']+'.json'),{})
            if promoted.get('status')=='PASS' and promoted.get('verified') is True and st.get('status') not in pool.LIVE|pool.FINISHED and all((cp/p).is_file() for p in ['params/_METADATA','params/manifest.ocdbt']) and (cp/'assets').is_dir():
                for job in waiting:self.errors[job['name']]='WAIT_RUNNABLE_HIGHER_PRIORITY_ROUND2'
                return []
        return waiting
    def tick(self):
        super().tick()
        if self.jobs and all(self.state(j['name']).get('status') in pool.FINISHED for j in self.jobs.values()):
            report=subprocess.run([pool.SIM,'-B',str(FILE.with_name('supplemental_e1_report_20261029.py'))],
                capture_output=True,text=True,timeout=180,env=dict(os.environ,CUDA_VISIBLE_DEVICES='',JAX_PLATFORMS='cpu'))
            pool.atomic(HERE/'REPORT_EXIT.json',dict(returncode=report.returncode,stdout=report.stdout,stderr=report.stderr,utc=pool.now()))
            pool.atomic(HERE/'COMPLETE.json',dict(status='COMPLETE' if report.returncode==0 else 'COMPLETE_REPORT_ERROR',utc=pool.now(),jobs={j['name']:self.state(j['name']) for j in self.jobs.values()}));raise SystemExit(0)

base.build_manifest=manifest;base.ExplicitPool=FinitePool;base.checkpoint_ready=ready
base.build_command=command;base.result_check=result;base.physical_gpus=physical

def supervise():
    HERE.mkdir(parents=True,exist_ok=True)
    with (HERE/'keeper.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB);argv=[sys.executable,'-B','-u',str(FILE),'--run']
        child=None;restarts=0;deadline=time.monotonic()+24*3600
        while time.monotonic()<deadline:
            if (HERE/'COMPLETE.json').exists():return 0
            if child is None or child.poll() is not None:
                if child:restarts+=1
                if restarts>3:pool.atomic(HERE/'keeper.json',dict(status='FAILED_RESTART_LIMIT',utc=pool.now()));return 4
                with (HERE/('controller_'+str(time.time_ns())+'.log')).open('x') as log:
                    child=subprocess.Popen(argv,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
            pool.atomic(HERE/'keeper.json',dict(status='RUNNING',pid=os.getpid(),child=pool.identity(child.pid),restarts=restarts,utc=pool.now()));time.sleep(15)
        return 5

if __name__=='__main__':
    if '--supervise' in sys.argv:raise SystemExit(supervise())
    raise SystemExit(base.main())
