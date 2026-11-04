"""Finite authorized CRAFT chain. GPU locks, persistent receipts, no eval kills.

Deliberately not named queue.py: that would shadow the Python standard library
when the training launcher imports torch from this directory.
"""
import argparse
import datetime
import fcntl
import hashlib
import json
import os
import re
from pathlib import Path
import socket
import signal
import subprocess
import sys
import time
import traceback

HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[1]
PY=ROOT.parents[3]/'shared/envs/openpi-fore-v2/bin/python'
RUNTIME=HERE/'runtime'
POLICY=ROOT/'eval/a100_eval_20261030/SCHEDULER_POLICY_20261031.json'
NAMES={'s1':'craft_20261031_s1_fmonly_s42','full':'craft_20261031_full_s42','control':'craft_20261031_fmonly_s42'}


def utc():return datetime.datetime.now(datetime.timezone.utc).isoformat()
def atomic(p,data):
    p.parent.mkdir(parents=True,exist_ok=True);tmp=p.with_name(p.name+'.'+str(os.getpid())+'.tmp')
    tmp.write_text(json.dumps(data,indent=2)+'\n');tmp.replace(p)

def progress(text):
    lock=ROOT/'validation/g4_weekend_monitor/progress.lock'
    with lock.open('a') as f:
        fcntl.flock(f,fcntl.LOCK_EX)
        stamp=datetime.datetime.now(datetime.timezone(datetime.timedelta(hours=8))).strftime('%Y-%m-%d %H:%M')
        with (ROOT/'docs/G4_PROGRESS.md').open('a') as out:out.write(f'\n\n### {stamp} 北京：CRAFT 自动执行\n\n{text}\n')

def identity(pid):
    return dict(pid=pid,start_ticks=int(Path('/proc',str(pid),'stat').read_text().rsplit(')',1)[1].split()[19]))

def alive(who):
    try:
        return who==identity(who['pid']) and Path('/proc',str(who['pid']),'stat').read_text().rsplit(')',1)[1].split()[0]!='Z'
    except (OSError,KeyError):return False

def state(phase,**kwargs):atomic(RUNTIME/'CURRENT.json',dict(phase=phase,utc=utc(),owner=identity(os.getpid()),**kwargs))

def gpu_snapshot():
    rows=subprocess.check_output(['nvidia-smi','--query-gpu=index,uuid,memory.total,memory.used','--format=csv,noheader,nounits'],text=True,timeout=20)
    cards={int(r.split(',')[0]):[v.strip() for v in r.split(',')] for r in rows.splitlines()}
    apps=subprocess.check_output(['nvidia-smi','--query-compute-apps=pid,gpu_uuid','--format=csv,noheader,nounits'],text=True,timeout=20)
    busy={r.split(',')[-1].strip() for r in apps.splitlines() if r.strip()}
    return cards,busy,apps

def acquire(gpus):
    handles=[]
    try:
        for g in gpus:
            f=(ROOT/'validation/recovery_20261026'/f'gpu{g}.lock').open('a');handles.append(f)
            fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
        cards,busy,_=gpu_snapshot()
        if any(cards[g][1] in busy or int(cards[g][3])>256 or int(cards[g][2])<70000 for g in gpus):
            raise BlockingIOError('Occupied card or insufficient measured memory')
        return handles
    except BlockingIOError:
        for f in handles:f.close()
        return None
    except Exception:
        for f in handles:f.close()
        raise

def drain(started, enabled=True):
    with (POLICY.parent/'queue_revision.lock').open('a') as f:
        fcntl.flock(f,fcntl.LOCK_EX)
        p=json.loads(POLICY.read_text())
        if p.get('training_drain',{}).get('owner')!='craft_20261031':
            raise RuntimeError('Drain ownership changed; refusing to overwrite')
        p['training_drain'].update(training_started=started,enabled=enabled,updated_utc=utc())
        atomic(POLICY,p)

def checkpoint_events():
    for stage,steps in [('full',4000),('full',9000),('control',9000)]:
        cp=ROOT/'checkpoints/pi05_aloha_full_base'/NAMES[stage]/str(steps)
        event=RUNTIME/'eval_requests'/f'{stage}_{steps}.json'
        if (cp/'_CHECKPOINT_METADATA').exists() and (cp/'params/_METADATA').exists() and not event.exists():
            atomic(event,dict(status='READY_FOR_H20_DEV',checkpoint=str(cp),stage=stage,steps=steps,utc=utc(),
                required_baseline='motiona100_20261027_v2_push_s42',replicates=[0,1],dev='odd scene IDs + screen2',
                test_locked=True,service=str(ROOT/'eval/craft_serve_20261031.py')))
            progress(f'{stage} checkpoint {steps} 已完整保存，H20 dev 评测请求：`{event.relative_to(ROOT)}`。须同机同批补 FM42；这是待派发请求，不代表评测已启动。')

def run_child(label,args,gpus,locks):
    directory=RUNTIME/'jobs'/label;directory.mkdir(parents=True,exist_ok=True)
    if (directory/'TERMINAL.json').exists():
        return json.loads((directory/'TERMINAL.json').read_text())
    log=directory/f'train_{time.time_ns()}.log'
    command=[str(PY),'-u','-B',str(HERE/'launch.py'),'--mode','train',*args]
    env=dict(os.environ,CUDA_VISIBLE_DEVICES=','.join(map(str,gpus)),JAX_PLATFORMS='cuda',
             OMP_NUM_THREADS='8',OPENBLAS_NUM_THREADS='1',PYTHONDONTWRITEBYTECODE='1',
             XLA_PYTHON_CLIENT_PREALLOCATE='false',CRAFT_LOCK_FDS=','.join(str(x.fileno()) for x in locks))
    with log.open('x') as f:
        started=time.monotonic();peak={str(g):0 for g in gpus}
        runner=['/usr/bin/python3','-B',str(HERE/'train_runner.py'),'--directory',str(directory),'--',*command]
        child=subprocess.Popen(runner,stdin=subprocess.DEVNULL,stdout=f,stderr=subprocess.STDOUT,
            env=env,cwd=ROOT,pass_fds=tuple(x.fileno() for x in locks))
        receipt=dict(status='RUNNING',started_utc=utc(),owner=identity(child.pid),command=command,
                     log=str(log),gpus=gpus)
        atomic(directory/'STARTED.json',receipt)
        progress(f'启动 {label}，GPU {gpus}，PID {child.pid}，日志 `{log.relative_to(ROOT)}`。')
        while child.poll() is None:
            cards,_,apps=gpu_snapshot();state('RUNNING_'+label,child=identity(child.pid),log=str(log),cards=cards,compute_apps=apps)
            for g in gpus:peak[str(g)]=max(peak[str(g)],int(cards[g][3]))
            content=log.read_text(errors='replace')
            if re.search(r'(?:loss|grad_norm|craft_[a-z_]+)\s*=\s*(?:nan|[+-]?inf)\b',content,re.I):
                trainer=json.loads((directory/'TRAINER_PID.json').read_text())
                progress(f'{label} 日志出现非有限训练值，仅终止本队列持有的训练 PID {trainer["pid"]}。')
                current=Path('/proc',str(trainer['pid']),'cmdline').read_bytes().decode().split('\0')[:-1]
                if current!=trainer['argv']:raise RuntimeError('Trainer identity changed')
                os.kill(trainer['pid'],signal.SIGTERM);child.wait(timeout=60);break
            checkpoint_events();time.sleep(20)
        output=log.read_text(errors='replace')
        finite=not bool(re.search(r'(?:loss|grad_norm|craft_[a-z_]+):?\s*[=:]\s*(?:nan|[+-]?inf)\b',output,re.I))
        terminal=dict(receipt,status='COMPLETE' if child.returncode==0 and finite else 'FAILED',exit_code=child.returncode,
                      finite_logged_metrics=finite,
                      total_wall_s=time.monotonic()-started,peak_gpu_used_mb=peak,
                      logged_s_per_it=re.findall(r'([\d.]+)s/it',output)[-5:],
                      finished_utc=utc(),oom=any(x in output.lower() for x in ['resource_exhausted','out of memory']))
        atomic(directory/'TERMINAL.json',terminal)
        progress(f'{label} {terminal["status"]}，exit={child.returncode}。完整日志和失败原件均保留。')
        return terminal

def run():
    if socket.gethostname()!='deepx-a100-40g-3':raise ValueError('Wrong host')
    RUNTIME.mkdir(parents=True,exist_ok=True)
    lock=(RUNTIME/'queue.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    release=(ROOT/'docs/G4_PROGRESS.md').read_text()
    if 'claude-craft-release-20261031' not in release:raise ValueError('Missing authorized release')
    proof=json.loads((HERE/'CPU_ACCEPTANCE.json').read_text())
    if proof['status']!='PASS':raise ValueError('CPU contracts not passed')
    for name,digest in proof['source_sha256'].items():
        if hashlib.sha256((ROOT/name).read_bytes()).hexdigest()!=digest:raise ValueError('Changed source '+name)
    for job in sorted((RUNTIME/'jobs').glob('*')):
        if (job/'TERMINAL.json').exists() or not (job/'STARTED.json').exists():continue
        receipt=json.loads((job/'STARTED.json').read_text())
        while alive(receipt['owner']):
            state('ADOPTING_'+job.name,child=receipt['owner']);checkpoint_events();time.sleep(20)
        exit_path=job/'EXIT.json'
        if not exit_path.exists():raise RuntimeError('Orphaned run without durable exit: '+str(job))
        ex=json.loads(exit_path.read_text());output=Path(receipt['log']).read_text(errors='replace')
        finite=not bool(re.search(r'(?:loss|grad_norm|craft_[a-z_]+)\s*=\s*(?:nan|[+-]?inf)\b',output,re.I))
        atomic(job/'TERMINAL.json',dict(receipt,status='COMPLETE' if ex['returncode']==0 and finite else 'FAILED',
            exit_code=ex['returncode'],finite_logged_metrics=finite,finished_utc=utc(),recovered_from_durable_runner=True,
            oom=any(x in output.lower() for x in ['resource_exhausted','out of memory'])))
    for group in ['single','all']:
        while True:
            policy=json.loads(POLICY.read_text())
            if not policy.get('training_drain',{}).get('enabled'):raise RuntimeError('A100 eval drain disabled externally')
            choices=[[i] for i in range(8)] if group=='single' else [list(range(8))]
            for gpus in choices:
                handles=acquire(gpus)
                if handles:break
            else:
                cards,_,apps=gpu_snapshot();state('WAIT_'+group.upper()+'_GPU',cards=cards,compute_apps=apps);time.sleep(20);continue
            break
        try:
            if group=='single':
                result=run_child('smoke20',['--stage','full','--smoke','20'],gpus,handles)
                if result['status']!='COMPLETE':raise RuntimeError('Single GPU smoke failed; inspect actual failure')
                continue
            k=16
            drain(started=True)
            result=run_child('smoke50_k16',['--stage','full','--smoke','50'],gpus,handles)
            if result['status']!='COMPLETE' and result['oom']:
                k=8
                result=run_child('smoke50_k8',['--stage','full','--smoke','50','--aux-samples','8'],gpus,handles)
            if result['status']!='COMPLETE':raise RuntimeError('8 GPU smoke failed; no formal training')
            for stage in ['s1','full','control']:
                result=run_child(stage,['--stage',stage,'--aux-samples',str(k)],gpus,handles)
                if result['status']!='COMPLETE':raise RuntimeError(stage+' failed; inspect before continuing')
                checkpoint_events()
        finally:
            for f in handles:f.close()
    drain(started=False,enabled=False)
    state('TRAINING_COMPLETE');progress('CRAFT S1、S2、瓶颈对照均训练完成；评测队列恢复派发。行为结论仍等待 dev/test 评测。')

def supervise():
    RUNTIME.mkdir(parents=True,exist_ok=True)
    lock=(RUNTIME/'supervisor.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    for attempt in range(4):
        current=json.loads((RUNTIME/'CURRENT.json').read_text()) if (RUNTIME/'CURRENT.json').exists() else {}
        if current.get('phase') in ('TRAINING_COMPLETE','NEEDS_ATTENTION'):return
        with (RUNTIME/f'queue_attempt{attempt}_{time.time_ns()}.log').open('x') as log:
            child=subprocess.Popen(['/usr/bin/python3','-u','-B',str(Path(__file__)),'--run'],stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT)
            born=time.time();pinned=identity(child.pid)
            while child.poll() is None:
                current=json.loads((RUNTIME/'CURRENT.json').read_text()) if (RUNTIME/'CURRENT.json').exists() else {}
                atomic(RUNTIME/'SUPERVISOR.json',dict(status='RUNNING',utc=utc(),owner=identity(os.getpid()),child=pinned,attempt=attempt))
                stamp=datetime.datetime.fromisoformat(current['utc']).timestamp() if current.get('utc') else born
                if time.time()-max(stamp,born)>1200:
                    if alive(pinned):os.kill(pinned['pid'],signal.SIGTERM)
                    child.wait(timeout=60);break
                time.sleep(20)
            if child.returncode==0:return
    atomic(RUNTIME/'SUPERVISOR.json',dict(status='RESTART_LIMIT',utc=utc()))
    progress('CRAFT 看门狗重启达到 3 次上限；原任务和日志保留，需检查错误。')


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--run',action='store_true');p.add_argument('--supervise',action='store_true');a=p.parse_args()
    if a.supervise:supervise();raise SystemExit()
    if not a.run:print('Plan: wait idle GPU → smoke20 → wait all8 → smoke50 → S1 → S2 → control');raise SystemExit()
    try:run()
    except Exception:
        error=traceback.format_exc();state('NEEDS_ATTENTION',error=error);progress('CRAFT 执行未完成，错误已保留：\n```\n'+error+'\n```');raise
