"""Finite rep1 E0 cohort. Existing ready E0/E1 jobs retain scheduling priority."""
import argparse
import fcntl
import inspect
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
import textwrap
import time
from types import SimpleNamespace
import exploration_h20_queue_20261027 as base
from e0_noise_eval_launch_20261028 import MODELS, method

FILE=Path(__file__).resolve();ROOT=FILE.parents[1];HERE=ROOT/'validation/e0_noise_replicates_20261028'
pool=base.pool
base.HERE=HERE;base.__file__=str(FILE)
legacy_ready=base.ready_view
scope=dict(base.recovery.__dict__)
source=inspect.getsource(base.recovery.Recovery.checkpoint_ready).replace("'validation/recovery_20261026/checkpoints'", "'validation/followup_handoff_20261027/checkpoints'")
exec(compile(textwrap.dedent(source),'<followup_noise_ready>','exec'),scope)
followup_ready=scope['checkpoint_ready']
original_command=base.build_command
original_pending=base.ExplicitPool.pending

def ready(job):
    return (legacy_ready if job['exp'].endswith('_s42') else followup_ready)(None,job)
base.checkpoint_ready=ready

def build_manifest():
    jobs=[]
    for exp,service in MODELS.items():
        job=pool.make_job('e0_noise20261028_'+exp+'_rep1','e0',ROOT/'checkpoints/pi05_aloha_full_base'/exp/'5000',
             rep=1,priority=len(jobs),exp=exp,service=service,guidance_scale=1.5,port_base=64600+20*len(jobs))
        job.update(gpus=4,min_gpus=1);jobs.append(job)
    sources=[FILE,FILE.with_name('e0_noise_eval_launch_20261028.py'),FILE.with_name('step_eval_noise_rep_20261028.py'),FILE.with_name('step_noise_replicates_20261028.py')]
    return dict(protocol='authorized_independent_e0_noise_rep1_20261028',expected_host=base.HOST,jobs=jobs,
      source_plans={str(p):pool.sha(p) for p in sources},noise_entropy='[43,scene_seed,episode,step,call,20261028,1]',
      existing_rep0_unchanged=True,analysis_contract={'s42_rep1':'baseline_noise_diagnostic_only_do_not_replace_rep0_paired_comparisons','s43':'paired_same_noise_per_rep_then_equal_mean_within_training_seed','replicate_is_training_seed':False},comparisons={'s42_original_rep0':'e0_explore20261027_motiona100_20261027_v2_push_s42',
      's43_baseline_rep0':'e0_followup20261027_motiona100_20261027_v2_push_s43','s43_bridge_rep0':'e0_followup20261027_explore_e1_bridge_s43'})

def command(job,assigned,attempt):
    argv,env,output=original_command(job,assigned,attempt)
    assert argv[1].endswith('/explore_eval_launch_20261027.py')
    argv[1]=str(FILE.with_name('e0_noise_eval_launch_20261028.py'))
    # This launcher has no guidance-scale switch.
    i=argv.index('--guidance-scale');del argv[i:i+2]
    return argv,env,output

def result(job,assignment=None):
    out=base._result_check(job,assignment)
    if pool.read(ROOT/'eval/results'/job['name']/'METHOD_SPEC.json')!=method(job['service']):
        raise pool.old.Review('Rep1 service/noise method proof differs')
    proof=list((ROOT/'eval/results'/job['name']).glob('NOISE_REPLICATE_shard*.json'))
    if not proof or any(pool.read(p,{}).get('replicate')!=1 for p in proof):
        raise pool.old.Review('Missing actual rep1 worker noise evidence')
    return out

def higher_ready_jobs():
    waiting=[]
    for relative in ('validation/exploration_eval_20261027','validation/followup_eval_20261027'):
        directory=ROOT/relative
        for job in pool.read(directory/'manifest.json',{}).get('jobs',[]):
            if job.get('kind') not in ('e0','e1'):continue
            state=pool.read(directory/'state'/(pool.slug(job['name'])+'.json'),{})
            if state.get('status') in pool.FINISHED:continue
            exp=job.get('exp')
            if not exp:continue
            markers=[ROOT/'validation'/kind/'checkpoints'/(exp+'.json') for kind in ('exploration_handoff_20261027','followup_handoff_20261027')]
            if any(p.exists() for p in markers):waiting.append(job['name'])
    return waiting

class FinitePool(base.ExplicitPool):
    def pending(self):
        output=original_pending(self);higher=higher_ready_jobs()
        if higher:
            for job in output:self.errors[job['name']]='WAIT_EXISTING_READY_EVALUATIONS: '+','.join(higher)
            return []
        return output
    def tick(self):
        super().tick()
        if self.jobs and all(self.state(j['name']).get('status') in pool.FINISHED for j in self.jobs.values()):
            pool.atomic(HERE/'COMPLETE.json',dict(status='COMPLETE',utc=pool.now(),jobs={j['name']:self.state(j['name']) for j in self.jobs.values()}))
            raise SystemExit(0)

base.ExplicitPool=FinitePool;base.build_manifest=build_manifest;base.build_command=command;base.result_check=result

def supervise():
    HERE.mkdir(parents=True,exist_ok=True)
    with (HERE/'keeper.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        attempts=0;child=None
        while not (HERE/'COMPLETE.json').exists():
            if child is None or child.poll() is not None:
                if child is not None:attempts+=1
                if attempts>3:
                    pool.atomic(HERE/'keeper.json',dict(status='FAILED_RESTART_LIMIT',pid=os.getpid(),utc=pool.now()));return 4
                with (HERE/('controller.a'+str(attempts)+'.log')).open('a') as log:
                    child=subprocess.Popen([sys.executable,'-B','-u',str(FILE),'--run'],stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
            pool.atomic(HERE/'keeper.json',dict(status='RUNNING',pid=os.getpid(),child=pool.identity(child.pid),restarts=attempts,utc=pool.now()))
            time.sleep(15)
        return 0
if __name__=='__main__':
    if '--supervise' in sys.argv:raise SystemExit(supervise())
    raise SystemExit(base.main())
