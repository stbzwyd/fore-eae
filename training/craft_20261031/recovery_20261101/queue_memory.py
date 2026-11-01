"""Resume the approved finite chain in separate memory-repair attempt dirs."""
import argparse
import fcntl
import json
import os
from pathlib import Path
import re
import signal
import subprocess
import sys
import time
import traceback

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
import craft_queue as queue

original_child=queue.run_child
def repaired_child(label,args,gpus,locks):
    directory=queue.RUNTIME/'jobs'/(label+'_mem1')
    os.environ['CRAFT_PROGRESS_PATH']=str(directory/'STEP.json')
    result=original_child(label+'_mem1',args,gpus,locks)
    # NFS close-to-open visibility can lag process exit. Preserve the first
    # receipt, then re-read settled stdout and verify observed smoke steps.
    initial=directory/'TERMINAL_INITIAL.json'
    if not initial.exists():
        initial.write_text(json.dumps(result,indent=2)+'\n')
    expected=20 if label=='smoke20' else 50 if label.startswith('smoke50') else None
    for retry in range(20):
        time.sleep(3)
        output=Path(result['log']).read_text(errors='replace')
        steps=[int(x) for x in re.findall(r'Step\s+(\d+):',output)]
        if '\x00' not in output and (result['exit_code']!=0 or
                (steps and (not expected or max(steps)>=expected-1))):
            break
        queue.state('VERIFYING_LOG_'+label,repair='memory_20261101',retry=retry)
    finite=bool(steps) and not bool(re.search(
        r'(?:loss|grad_norm|craft_[a-z_]+):?\s*[=:]\s*(?:nan|[+-]?inf)\b',output,re.I))
    result.update(oom=any(x in output.lower() for x in ['resource_exhausted','out of memory']),
                  finite_logged_metrics=finite,observed_last_logged_step=max(steps,default=None))
    durable=json.loads((directory/'STEP.json').read_text()) if (directory/'STEP.json').exists() else {}
    valid=durable.get('finite',False) and durable.get('step',0)>0
    if expected:valid=valid and durable.get('step',0)==expected
    result.update(durable_step=durable.get('step'),finite_recorded_metrics=valid,
                  status='COMPLETE' if result['exit_code']==0 and valid else 'FAILED')
    queue.atomic(directory/'TERMINAL.json',result)
    return result

queue.HERE=HERE
queue.run_child=repaired_child

def run():
    try:
        queue.run()
    except Exception:
        error=traceback.format_exc()
        queue.state('NEEDS_ATTENTION',error=error,repair='memory_20261101')
        queue.progress('CRAFT 显存修复链路停止，失败原件保留：\n```\n'+error+'\n```')
        raise

def supervise():
    with (queue.RUNTIME/'supervisor.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        for attempt in range(4):
            current=json.loads((queue.RUNTIME/'CURRENT.json').read_text())
            if current.get('phase') in ['NEEDS_ATTENTION','TRAINING_COMPLETE']:
                queue.atomic(queue.RUNTIME/'SUPERVISOR.json',dict(status='STOPPED_'+current['phase'],utc=queue.utc()))
                return
            log=HERE/f'queue_{attempt}_{time.time_ns()}.log'
            with log.open('x') as f:
                child=subprocess.Popen(['/usr/bin/python3','-u','-B',str(Path(__file__)),'--run'],
                    stdin=subprocess.DEVNULL,stdout=f,stderr=subprocess.STDOUT)
                identity=queue.identity(child.pid)
                born=time.time()
                while child.poll() is None:
                    queue.atomic(queue.RUNTIME/'SUPERVISOR.json',dict(status='RUNNING',utc=queue.utc(),
                        owner=queue.identity(os.getpid()),child=identity,attempt=attempt,repair='memory_20261101'))
                    current=json.loads((queue.RUNTIME/'CURRENT.json').read_text())
                    from datetime import datetime
                    heartbeat=datetime.fromisoformat(current['utc']).timestamp() if current.get('utc') else born
                    if time.time()-max(born,heartbeat)>1200:
                        if queue.alive(identity):os.kill(identity['pid'],signal.SIGTERM)
                        child.wait(timeout=60)
                        break
                    time.sleep(20)
                if child.returncode==0:
                    queue.atomic(queue.RUNTIME/'SUPERVISOR.json',dict(status='COMPLETE',utc=queue.utc()))
                    return
        queue.atomic(queue.RUNTIME/'SUPERVISOR.json',dict(status='RESTART_LIMIT',utc=queue.utc()))
        queue.progress('CRAFT 显存修复队列看门狗达到重启上限，需检查。')

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--run',action='store_true')
    parser.add_argument('--supervise',action='store_true')
    args=parser.parse_args()
    if args.supervise:supervise()
    elif args.run:run()
    else:print('Inspect only: CPU pass → smoke20_mem1 → smoke50_mem1 → S1 → full → control')
