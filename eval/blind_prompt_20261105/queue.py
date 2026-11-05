"""Finite H20-4 layer4 queue; waits behind bnsdev and both pilot evaluations."""
import argparse
import datetime as dt
import fcntl
import json
import os
from pathlib import Path
import signal
import socket
import subprocess
import sys
import time

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
SHARED=Path('/data/yandong.wang/workspace/fore/h20_shared_20261104')
WORK=SHARED/'eval/blind_prompt_20261105/runtime'
REGISTRY=WORK.parent/'REGISTRY_READY.json'
sys.path.insert(0,str(ROOT/'eval/gpu_pool_20261104'))
import admission
sys.path.insert(0,str(ROOT/'eval/hard_pool_20261105'))
from priority import pending as hard_work_pending


def utc():return dt.datetime.now(dt.timezone.utc).isoformat()
def read(p):
    try:return json.loads(Path(p).read_text())
    except FileNotFoundError:return {}
def atomic(p,v):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);t=p.with_name(p.name+'.'+str(os.getpid())+'.tmp');t.write_text(json.dumps(v,indent=2)+'\n');os.replace(t,p)
def identity(pid):
    try:
        p=Path('/proc')/str(pid);s=(p/'stat').read_text().rsplit(')',1)[1].split()
        return dict(pid=pid,ticks=int(s[19]),uid=p.stat().st_uid,state=s[0],argv=[x.decode() for x in (p/'cmdline').read_bytes().split(b'\0') if x])
    except OSError:return None
def alive(v):
    w=identity(v['pid']) if v else None
    return bool(w and w['state']!='Z' and w['uid']==os.getuid()
                and all(w[k]==v[k] for k in ('ticks','argv')))


def paused():
    if read(HERE/'RESUMED_BY_USER_20261105.json').get('status')=='RESUMED_BY_USER':return False
    return any(read(path).get('status')=='PAUSED_BY_FOCUS_20261105' for path in
        (HERE/'PAUSED_BY_FOCUS_20261105.json',WORK.parent/'PAUSED_BY_FOCUS_20261105.json'))


def gates():
    spec=read(HERE/'GATES.json')
    if not spec:return False,'WAIT_GATES_CONFIGURATION'
    for p in spec['required_e1']:
        v=read(p)
        if v.get('complete') is not True or v.get('episodes')!=160:return False,'WAIT_BNS_E1'
    return True,'READY'


def training_gang_ready():
    request=read(SHARED/'training/small_pilots_20261105/runtime_h20/H204_GANG_REQUEST.json')
    try:age=time.time()-dt.datetime.fromisoformat(request['utc']).timestamp()
    except (KeyError,TypeError,ValueError):return False
    return bool(0<=age<=600 and request.get('ready') is True and request.get('pending_arms'))


def publish_ready(state,jobs,ready,reason):
    running=sum(r.get('status')=='RUNNING' for r in state.get('jobs',{}).values())
    slots=max(0,4-running)
    eligible=[j['name'] for j in jobs if state.get('jobs',{}).get(j['name'],{}).get('status')
              not in ('RUNNING','COMPLETE','FAILED','SKIPPED') and condition_ready(j,state,jobs)] if ready else []
    active=bool(ready and eligible and slots)
    atomic(WORK/'READY_PENDING.json',dict(utc=utc(),machine='h20-4',ready=active,
        pending_jobs=len(eligible) if active else 0,eligible_jobs=eligible if active else [],
        available_slots=slots if active else 0,reason=reason))


def condition_ready(job, state, jobs):
    if job['condition']=='original':return True
    original=next(x for x in jobs if x['model']==job['model'] and x['condition']=='original')
    return state.get('jobs',{}).get(original['name'],{}).get('status')=='COMPLETE'


def free_cards():
    raw=subprocess.check_output(['nvidia-smi','--query-gpu=index,uuid,memory.used','--format=csv,noheader,nounits'],text=True,timeout=30)
    rows=[x.split(',') for x in raw.splitlines()]
    apps=subprocess.check_output(['nvidia-smi','--query-compute-apps=gpu_uuid','--format=csv,noheader'],text=True,timeout=30)
    occupied=set(apps.splitlines())
    return [int(i) for i,u,m in rows if u.strip() not in occupied and int(m)<=256]


def completed(job):
    root=Path(job['out']);summary=read(root/'summary.json')
    if not summary.get('complete') or summary.get('episodes')!=summary.get('expected') or summary.get('expected')!=80:return None
    traces=[read(p) for p in root.glob('PROMPT_TOKEN_TRACE_gpu*.json')]
    if not traces or any(p.get('status')!='PASS' for p in traces):return None
    if job['condition']=='empty' and any(p.get('request_lang')!='' or not p.get('explicit_empty_preserved') for p in traces):return None
    if job['condition']=='original':
        proofs=[read(p) for p in root.glob('*/episode*/ORIGINAL_IDENTITY.json')]
        if not proofs or any(p.get('status')!='PASS' for p in proofs):return None
    for task in job['tasks']:
        for ep in job['episodes']:
            row=read(root/task/f'episode{ep:03d}'/'result.json')
            if not row.get('complete') or row.get('prompt_condition')!=job['condition']:return None
    return summary


def adopt(state, jobs):
    """Recover controller restarts without starting another live native job."""
    processes=[]
    for p in Path('/proc').glob('[0-9]*'):
        v=identity(int(p.name))
        if v and v['uid']==os.getuid() and v['state']!='Z':processes.append(v)
    for job in jobs:
        rec=state['jobs'].get(job['name'],{})
        if rec.get('status')=='COMPLETE' or (rec.get('status')=='RUNNING' and alive(rec.get('runner'))):continue
        for folder in sorted((WORK/'attempts'/job['name']).glob('attempt*'),key=lambda p:int(p.name[7:])):
            actual=read(folder/'job.json')
            if not actual:continue
            live=next((v for v in processes if str(folder/'job.json') in v['argv'] and
                       any(any(arg.endswith('/eval/blind_prompt_20261105/'+n) for arg in v['argv'])
                           for n in ('runner.py','launch.py'))),None)
            summary=None if live else completed(actual)
            if live:
                gpu_flag='--gpu' if '--gpu' in live['argv'] else '--gpus'
                state['jobs'][job['name']]=dict(rec,status='RUNNING',attempt=int(folder.name[7:]),attempt_dir=str(folder),
                    actual_out=actual['out'],runner=live,gpu=int(live['argv'][live['argv'].index(gpu_flag)+1]),started_utc=rec.get('started_utc',utc()))
                break
            if summary:
                state['jobs'][job['name']]=dict(rec,status='COMPLETE',attempt=int(folder.name[7:]),attempt_dir=str(folder),
                    actual_out=actual['out'],summary=summary,finished_utc=utc(),completion_recovered=True)
                break


def run():
    if paused():return 0
    if socket.gethostname()!=admission.HOSTS['h20-4']:raise ValueError('Initial matched layer4 batch is H20-4 only')
    WORK.mkdir(parents=True,exist_ok=True)
    with (WORK/'queue.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        state=read(WORK/'CURRENT.json') or dict(jobs={});deadline=time.monotonic()+7*86400
        while time.monotonic()<deadline:
            if paused():
                state.update(phase='PAUSED_BY_FOCUS_20261105',utc=utc(),running_jobs_preserved=True)
                atomic(WORK/'CURRENT.json',state);publish_ready(state,[],False,state['phase']);return 0
            state.update(pid=os.getpid(),utc=utc(),machine='h20-4')
            registry=read(REGISTRY);jobs=registry.get('jobs',[])
            if not jobs:
                state['phase']='WAIT_CHECKPOINT_BINDINGS';atomic(WORK/'CURRENT.json',state)
                publish_ready(state,jobs,False,state['phase']);time.sleep(30);continue
            adopt(state,jobs)
            for job in jobs:
                rec=state['jobs'].get(job['name'],{})
                if rec.get('status')!='RUNNING' or alive(rec.get('runner')):continue
                folder=Path(rec['attempt_dir']);actual=read(folder/'job.json');exit=read(folder/'EXIT.json');summary=completed(actual)
                if exit.get('returncode')==0 and summary:
                    rec.update(status='COMPLETE',summary=summary,finished_utc=utc())
                else:
                    log=(folder/'native.log').read_text(errors='replace')[-8000:] if (folder/'native.log').exists() else ''
                    env=any(t in log.lower() for t in ('connection reset','connection refused','timed out','vulkan','cuda_error','out of memory','nfs','blockingioerror','selected gpu already'))
                    resource=exit.get('returncode')==75 or 'Selected GPU already' in log
                    retries=rec.get('environment_retries',0)+(int(env and not resource))
                    rec.update(status='WAIT_RESOURCE' if resource else 'RETRY_ENVIRONMENT' if env and retries<=3 else 'FAILED',
                        environment_retries=retries,error=log[-1500:],finished_utc=utc())
                atomic(folder/'TERMINAL.json',rec)
            for job in jobs:
                if job['condition']=='original':continue
                original=next(x for x in jobs if x['model']==job['model'] and x['condition']=='original')
                if state['jobs'].get(original['name'],{}).get('status')=='FAILED' and state['jobs'].get(job['name'],{}).get('status') not in ('RUNNING','COMPLETE','FAILED','SKIPPED'):
                    state['jobs'][job['name']]=dict(status='SKIPPED',reason='Matched original condition failed; other models continue',utc=utc())
            if all(state['jobs'].get(j['name'],{}).get('status') in ('COMPLETE','FAILED','SKIPPED') for j in jobs):
                state['phase']='COMPLETE_WITH_FAILURES' if any(r['status'] in ('FAILED','SKIPPED') for r in state['jobs'].values()) else 'COMPLETE'
                atomic(WORK/'CURRENT.json',state);atomic(WORK/'ALL_TERMINAL.json',dict(status=state['phase'],utc=utc(),jobs=state['jobs']))
                publish_ready(state,jobs,False,state['phase'])
                subprocess.run([sys.executable,'-B',str(HERE/'report.py'),'--state',str(WORK/'CURRENT.json'),'--out',str(WORK/'REPORT')],check=False)
                return 0
            allowed,reason=gates()
            window=admission.decision(host_key='h20-4')
            gang=training_gang_ready()
            if not allowed or not window['allowed'] or gang or hard_work_pending():
                state.update(phase=reason if not allowed else window['reason'] if not window['allowed'] else 'WAIT_PILOT_FOUR_GPU_TRAINING' if gang else 'WAIT_HARD_PRIORITY')
                atomic(WORK/'CURRENT.json',state);publish_ready(state,jobs,False,state['phase']);time.sleep(30);continue
            publish_ready(state,jobs,True,'READY_AFTER_S43_E1')
            free=free_cards();running=sum(r.get('status')=='RUNNING' for r in state['jobs'].values())
            for job in sorted(jobs,key=lambda x:x['priority']):
                if not free or running>=4:break
                if training_gang_ready() or hard_work_pending():break
                rec=state['jobs'].get(job['name'],{})
                if rec.get('status') in ('RUNNING','COMPLETE','FAILED','SKIPPED'):continue
                if not condition_ready(job,state,jobs):continue
                attempt=rec.get('attempt',-1)+1;folder=WORK/'attempts'/job['name']/f'attempt{attempt}'
                if folder.exists():
                    # Preserve a crash-before-state directory; do not reuse a
                    # possibly live native worker or overwrite its outputs.
                    state['jobs'][job['name']]=dict(rec,status='FAILED',error='Existing unadopted attempt; requires recorded recovery',attempt=attempt);continue
                actual=dict(job)
                if attempt:
                    actual['name']=job['name']+f'_retry{attempt}';actual['out']=str(Path(job['out']).parent/actual['name'])
                folder.mkdir(parents=True);atomic(folder/'job.json',actual);gpu=free.pop(0)
                with (folder/'runner.log').open('xb') as out:
                    child=subprocess.Popen([sys.executable,'-B','-u',str(HERE/'runner.py'),'--job',str(folder/'job.json'),'--gpu',str(gpu)],stdin=subprocess.DEVNULL,stdout=out,stderr=subprocess.STDOUT,start_new_session=True)
                state['jobs'][job['name']]=dict(status='RUNNING',attempt=attempt,attempt_dir=str(folder),actual_out=actual['out'],runner=identity(child.pid),gpu=gpu,started_utc=utc(),environment_retries=rec.get('environment_retries',0));running+=1
                atomic(WORK/'CURRENT.json',state)
            state.update(phase='EVALUATING' if running else 'WAIT_FREE_GPU',utc=utc());atomic(WORK/'CURRENT.json',state)
            publish_ready(state,jobs,not training_gang_ready(),state['phase']);time.sleep(20)
        atomic(WORK/'DEADLINE.json',dict(status='FINITE_7DAY_WAIT_LIMIT',utc=utc(),running_jobs_preserved=True))
        publish_ready(state,[],False,'FINITE_7DAY_WAIT_LIMIT');return 5


def supervise():
    if paused():return 0
    WORK.mkdir(parents=True,exist_ok=True)
    with (WORK/'supervisor.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB);child=None;who=None;restarts=0;deadline=time.monotonic()+7*86400
        while time.monotonic()<deadline:
            if paused():return 0
            s=read(WORK/'CURRENT.json')
            if s.get('phase') in ('COMPLETE','COMPLETE_WITH_FAILURES'):return 0
            if child is not None and child.poll() is None:
                age=time.time()-dt.datetime.fromisoformat(s.get('utc',utc())).timestamp()
                if age>1200 and alive(who):os.kill(child.pid,signal.SIGTERM);child.wait(timeout=15)
            if child is None or child.poll() is not None:
                if child is not None:restarts+=1
                if restarts>3:atomic(WORK/'SUPERVISOR_FAILED.json',dict(status='CPU_RESTART_LIMIT',utc=utc()));return 4
                with (WORK/f'controller_{time.time_ns()}.log').open('xb') as out:child=subprocess.Popen([sys.executable,'-B','-u',str(HERE/'queue.py'),'--run'],stdin=subprocess.DEVNULL,stdout=out,stderr=subprocess.STDOUT,start_new_session=True)
                who=identity(child.pid)
            atomic(WORK/'SUPERVISOR.json',dict(status='RUNNING',utc=utc(),pid=os.getpid(),controller=who,restarts=restarts));time.sleep(15)
        return 5


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--run',action='store_true');p.add_argument('--supervise',action='store_true');a=p.parse_args();raise SystemExit(supervise() if a.supervise else run())
