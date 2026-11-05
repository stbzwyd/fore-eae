"""Finite hard-dev8: s43 nine first, then protect unseen16's two-card capacity.

Reuses the early campaign's attempt/batch, durable runner, two-card limit and
both GPU lock namespaces. No remote login, drain mutation, or training launch.
"""
import argparse
import datetime
import fcntl
import hashlib
import json
import os
from pathlib import Path
import signal
import socket
import subprocess
import sys
import time

HERE=Path(__file__).resolve().parent
E=HERE.parents[1]
SCALE=E/'validation/scaleup_20261104'
sys.path.insert(0,str(SCALE))
import early_eval_queue as base
sys.path.insert(0,str(HERE))
import append_bn43 as addition

ROOT=base.SHARED/'validation/hard8_20261104_h20'
EARLY=base.SHARED/'validation/scaleup_20261104_early_h20'
MODELS=['fm42','bottleneck42']
read=base.read
atomic=base.atomic
S43_PENDING=base.priority_pending
bn43_pending=addition.pending


def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def active_early_gpus(early_root=EARLY):
    cards=set()
    for start in (Path(early_root)/'runtime/jobs').glob('*/attempt*/STARTED.json'):
        directory=start.parent
        if (directory/'EXIT.json').exists():continue
        receipt=read(start);gpu=receipt.get('gpu')
        if gpu is None:continue  # CPU reports/controllers never count as capacity.
        owner=receipt.get('owner',{})
        valid=base.alive(owner)
        if not valid:
            # The durable runner can die while its actual command survives.
            # Adopt only its recorded argv AND original process group.
            trainer=read(directory/'TRAINER_PID.json')
            try:
                proc=Path('/proc',str(trainer['pid']))
                argv=proc.joinpath('cmdline').read_bytes().decode().split('\0')[:-1]
                state=proc.joinpath('stat').read_text().rsplit(')',1)[1].split()[0]
                valid=state!='Z' and argv==trainer['argv'] and os.getpgid(trainer['pid'])==owner['pid']
            except (OSError,KeyError):pass
        if valid:cards.add(int(gpu))
    return sorted(cards)


def waiting_for_prior(early_root=EARLY):
    priority=S43_PENDING()
    if priority:return dict(phase='WAIT_S43_NINE',pending=priority)
    state=read(Path(early_root)/'runtime/CURRENT.json')
    if state.get('phase') in base.TERMINAL:
        return dict(phase='READY',reason='UNSEEN16_TERMINAL',early_state=state['phase'],
                    early_failed_or_partial=state['phase']!='COMPLETE')
    cards=active_early_gpus(early_root)
    if len(cards)<2:
        return dict(phase='WAIT_UNSEEN16_CAPACITY',early_state=state.get('phase','NOT_STARTED'),early_active_gpus=cards)
    return dict(phase='READY',reason='UNSEEN16_USING_ITS_TWO_CARDS',early_state=state.get('phase'),early_active_gpus=cards)


def hard_priority_pending():
    prior=waiting_for_prior()
    return [] if prior['phase']=='READY' else [prior['phase'],*prior.get('pending',[])]


def install_priority():
    # Process-local adapter only: base.Campaign.attempt resolves this callback
    # again on EVERY GPU acquisition pass, including while waiting for a card.
    base.priority_pending=hard_priority_pending


class Campaign(base.Campaign):
    def command(self,script,*args,sim=False):
        sys.path.insert(0,str(E/'eval'))
        import eae_launch
        return [str(eae_launch.SIM) if sim else base.PY,'-u','-B',str(HERE/script),*map(str,args)]

    def await_priority(self):
        while True:
            prior=waiting_for_prior()
            atomic(self.runtime/'PRIORITY.json',dict(utc=base.utc(),**prior))
            if prior['phase']=='READY':return
            self.state(prior['phase'],prior=prior)
            time.sleep(20)

    def attempt(self,job):
        # Check at each new task boundary, not just at initial startup. Native
        # attempt() additionally checks s43 while waiting for a physical card.
        if job.get('gpu',True):self.await_priority()
        return super().attempt(job)

    def model_jobs(self,path,kind=None):
        jobs=[]
        for entry in read(path).get('jobs',[]):
            spec=read(entry['job'])
            if kind is not None and spec['kind']!=kind:continue
            jobs.append(dict(name=entry['name'],command=self.command('launch_eval.py','--job',entry['job'],'--gpu','{gpu}'),
                             summary=str(Path(spec['out'])/'summary.json')))
        return jobs

    def run_bn43_addition(self):
        if not bn43_pending(self.root):return
        if not (self.root/'paired/JOBS.json').exists():
            atomic(self.root/addition.ADDITION/'ALL_TERMINAL.json',dict(status='SKIPPED_NO_FROZEN_PAIRED_JOBS',
                utc=base.utc(),scene_generation_not_restarted=True))
            return
        if not self.cpu('prepare_bn43_20261105',self.command('prepare.py','append-bn43','--root',self.root)):
            atomic(self.root/addition.ADDITION/'ALL_TERMINAL.json',dict(status='PREPARATION_FAILED',
                utc=base.utc(),failures=self.failures))
            return
        index=self.root/addition.ADDITION/'JOBS.json'
        self.batch('bn43_e0_20261105',self.model_jobs(index,'e0'))
        for rep in (0,1):
            self.cpu(f'report_e0_bn43_20261105_r{rep}',self.command('report.py','e0','--root',self.root,
                '--replicate',rep,'--include-bn43',sim=True))
        self.batch('bn43_e1_20261105',self.model_jobs(index,'e1'))
        self.cpu('report_e1_bn43_20261105',self.command('report.py','e1','--root',self.root,'--include-bn43',sim=True))
        atomic(self.root/addition.ADDITION/'ALL_TERMINAL.json',dict(status='COMPLETE_WITH_ERRORS' if self.failures else 'COMPLETE',
            utc=base.utc(),failures=self.failures,original_jobs_reused_unchanged=True))

    def run(self):
        if socket.gethostname()!=base.HOST:raise RuntimeError('Hard8 is H20-4 only')
        self.runtime.mkdir(parents=True,exist_ok=True)
        lock=(self.runtime/'queue.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if read(self.runtime/'CURRENT.json').get('phase') in base.TERMINAL:
            if not bn43_pending(self.root):return
            self.await_priority()
            self.run_bn43_addition()
            self.state('COMPLETE_WITH_ERRORS' if self.failures else 'COMPLETE',failures=self.failures,
                addition_only=True,original_jobs_not_restarted=True)
            return
        self.await_priority()
        from prepare_eval import write
        plan=read(HERE/'PLAN.json');tasks=plan['tasks50']
        assert len(tasks)==len(set(tasks))==8
        registry=read(self.models)
        if set(MODELS+['b0_calibration'])-set(registry):raise ValueError('Need FM42, bottleneck42 and B0 calibration registry')
        write(self.root/'MODEL_REGISTRY.json',{k:registry[k] for k in MODELS+['b0_calibration']})
        atomic(self.root/'CAMPAIGN.json',dict(host=base.HOST,task_config='demo_randomized',plan_sha256=sha(HERE/'PLAN.json'),
            tasks=tasks,models=MODELS,scene_count=160,e0_noise_replicates=[0,1],e1_noise_replicates=[0],max_gpu_cards=2,
            priority='s43_nine_terminal_then_protect_unseen16_two_card_capacity',source_workers_modified=False,
            interpretation='Hard-domain evaluation on original dev8; CF exposure follows historical model data, not new-task CF-unseen'))
        self.batch('generate_scenes',[dict(name='scene_'+t,sim=True,
            command=self.command('generate.py','worker','--root',self.scenes,'--task',t,sim=True)) for t in tasks])
        available=[t for t in tasks if read(self.scenes/'runtime'/t/'COMPLETE.json').get('complete')]
        atomic(self.root/'SCENE_STATUS.json',dict(requested=tasks,complete_tasks=available,
            missing_tasks=[t for t in tasks if t not in available],task_config='demo_randomized'))
        if not available:
            self.state('COMPLETE_WITH_ERRORS',reason='No complete hard task panel',failures=self.failures);return
        subset=','.join(available)
        if not self.cpu('freeze_scenes',self.command('generate.py','freeze','--root',self.scenes,'--tasks',subset)):
            self.state('COMPLETE_WITH_ERRORS',reason='Hard scene freeze failed',failures=self.failures);return
        prepared={}
        for label,models in [('paired',','.join(MODELS)),('calibration','b0_calibration')]:
            ok=self.cpu('prepare_'+label,self.command('prepare.py','jobs','--scene-root',self.scenes,
                '--output',self.root/label,'--models',self.root/'MODEL_REGISTRY.json','--select',models,
                '--label','hard8_'+label,'--machine','h20-4','--tasks',subset))
            if ok:prepared[label]=self.root/label/'JOBS.json'
        jobs=self.model_jobs(prepared['calibration']) if 'calibration' in prepared else []
        jobs += [dict(name='feasible_'+t,sim=True,command=self.command('cf_feasibility_worker.py',
            '--scene-root',self.scenes,'--output',self.root/'cf_feasibility','--task',t,sim=True)) for t in available]
        self.batch('calibration_feasibility',jobs)
        for entry in read(self.root/'calibration/JOBS.json').get('jobs',[]):
            spec=read(entry['job']);target=Path(spec['out'])/spec['tasks'][0]
            link=self.root/'calibration_view'/spec['tasks'][0];link.parent.mkdir(exist_ok=True)
            if link.is_symlink():
                if link.resolve()!=target.resolve():raise ValueError('Calibration source changed')
            elif not link.exists():link.symlink_to(target,target_is_directory=True)
        if 'paired' in prepared:
            self.batch('paired_e0',self.model_jobs(prepared['paired'],'e0'))
            for rep in (0,1):
                self.cpu(f'report_e0_r{rep}',self.command('report.py','e0','--root',self.root,'--replicate',rep,sim=True))
            self.batch('paired_e1',self.model_jobs(prepared['paired'],'e1'))
            self.cpu('report_e1',self.command('report.py','e1','--root',self.root,sim=True))
        self.run_bn43_addition()
        self.state('COMPLETE_WITH_ERRORS' if self.failures else 'COMPLETE',failures=self.failures,
            requested_tasks=8,complete_scene_tasks=len(available),results_preserved=True)


def supervise(a):
    if socket.gethostname()!=base.HOST:raise RuntimeError('Hard8 is H20-4 only')
    root=base.shared_root(a.root);runtime=root/'runtime';runtime.mkdir(parents=True,exist_ok=True)
    lock=(runtime/'supervisor.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    for retry in range(4):
        if read(runtime/'CURRENT.json').get('phase') in base.TERMINAL and not bn43_pending(root):return
        with (runtime/f'controller_{retry}_{time.time_ns()}.log').open('x') as stream:
            child=subprocess.Popen([base.PY,'-u','-B',str(Path(__file__)),'--run','--root',str(root),
                '--models',str(a.models),'--gpus',a.gpus],stdin=subprocess.DEVNULL,stdout=stream,stderr=subprocess.STDOUT,start_new_session=True)
        born=time.time();who=base.identity(child.pid)
        while child.poll() is None:
            atomic(runtime/'SUPERVISOR.json',dict(status='RUNNING',child=who,utc=base.utc(),attempt=retry))
            stamp=datetime.datetime.fromisoformat(read(runtime/'CURRENT.json').get('utc',base.utc())).timestamp()
            if time.time()-max(stamp,born)>1200:
                if base.alive(who):os.kill(who['pid'],signal.SIGTERM)
                child.wait(timeout=30);break
            time.sleep(20)
        if child.returncode==0:return
    atomic(runtime/'CURRENT.json',dict(phase='FAILED',utc=base.utc(),reason='Controller recovery exhausted; existing durable workers retained'))


def main():
    p=argparse.ArgumentParser();p.add_argument('--run',action='store_true');p.add_argument('--supervise',action='store_true')
    p.add_argument('--root',type=Path,default=ROOT);p.add_argument('--models',type=Path)
    p.add_argument('--gpus',default='0,1,2,3,4,5,6,7')
    a=p.parse_args();gpus=list(map(int,a.gpus.split(',')))
    if not gpus or len(gpus)!=len(set(gpus)) or not set(gpus)<=set(range(8)):p.error('Use unique physical GPU indices 0..7')
    if not(a.run or a.supervise):
        print(json.dumps(dict(status='PLAN_ONLY',host=base.HOST,task_config='demo_randomized',tasks=read(HERE/'PLAN.json').get('tasks50'),
            scene_count=160,policy_e0_jobs=48,policy_e1_jobs=24,b0_jobs=8,cf_jobs=8,max_gpus=2,
            models=MODELS+['bottleneck43'],bn43_additional_jobs=24,original_jobs_preserved=True,
            output=str(a.root),priority='s43 nine terminal -> early unseen16 has two active GPUs or is terminal -> spare GPUs for hard8',gpu_started=False),indent=2));return
    if not a.models:p.error('--models required')
    if socket.gethostname()!=base.HOST:raise RuntimeError('H20-4 only; no files written on other hosts')
    if a.supervise:return supervise(a)
    install_priority()
    c=Campaign(a.root,a.models,gpus)
    try:c.run()
    except Exception as exc:
        c.state('RECOVERY_REQUIRED',error=repr(exc));raise


if __name__=='__main__':main()
