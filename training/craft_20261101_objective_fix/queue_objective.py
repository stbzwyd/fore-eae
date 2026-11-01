"""Prepared independent objective-repair queue; default action is plan only.

No old queue, process, proof, checkpoint or transfer outbox is changed here.
An explicit handoff must retire the old queue before this one may run.
"""
import argparse
import fcntl
import importlib.util
import json
import os
from pathlib import Path
import re
import signal
import subprocess
import time
import traceback

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
ORIGINAL = ROOT/'training/craft_20261031'
spec = importlib.util.spec_from_file_location('craft_obj14_base_queue',ORIGINAL/'craft_queue.py')
queue = importlib.util.module_from_spec(spec)
spec.loader.exec_module(queue)
spec = importlib.util.spec_from_file_location('craft_obj14_launcher_contract',HERE/'launch.py')
launcher = importlib.util.module_from_spec(spec)
spec.loader.exec_module(launcher)
native_child = queue.run_child
queue.HERE = HERE
queue.RUNTIME = HERE/'runtime'
queue.NAMES = dict(launcher.NAMES)


def assert_old_queue_inactive():
    old = ORIGINAL/'runtime'
    for filename in ['CURRENT.json','SUPERVISOR.json']:
        path = old/filename
        if not path.exists():
            continue
        value = json.loads(path.read_text())
        for key in ['owner','child']:
            who = value.get(key)
            if who and queue.alive(who):
                raise RuntimeError('Old CRAFT queue is still alive; root handoff required: '+filename+' '+key)


def checkpoint_events():
    for stage,steps in [('full',4000),('full',9000),('control',9000)]:
        cp = ROOT/'checkpoints/pi05_aloha_full_base'/queue.NAMES[stage]/str(steps)
        event = queue.RUNTIME/'eval_requests'/f'{stage}_{steps}.json'
        if (cp/'_CHECKPOINT_METADATA').exists() and (cp/'params/_METADATA').exists() and not event.exists():
            queue.atomic(event,dict(status='READY_FOR_H20_DEV',objective_revision='obj14_tmask_20261101',
                checkpoint=str(cp),experiment=queue.NAMES[stage],stage=stage,steps=steps,utc=queue.utc(),
                required_baseline='motiona100_20261027_v2_push_s42',replicates=[0,1],
                dev='odd scene IDs + screen2',test_locked=True,
                service=str(ROOT/'eval/craft_serve_20261031.py'),
                transfer_requirement='Use separate objective-fix outbox and experiment-aware receiver; see INTEGRATION_PLAN.md'))
            queue.progress(f'CRAFT obj14 {stage}/{steps} 已保存，请求位于 `{event.relative_to(ROOT)}`。'
                '新中转接续须另行部署；请求不等于评测已开始。')


def objective_child(label,args,gpus,locks):
    actual = 'smoke50_obj1' if label=='smoke50_k16' else label+'_obj1'
    directory = queue.RUNTIME/'jobs'/actual
    os.environ['CRAFT_PROGRESS_PATH'] = str(directory/'STEP.json')
    result = native_child(actual,args,gpus,locks)
    initial = directory/'TERMINAL_INITIAL.json'
    if not initial.exists():
        initial.write_text(json.dumps(result,indent=2)+'\n')
    output = Path(result['log']).read_bytes().replace(b'\0',b'').decode(errors='replace')
    durable = json.loads((directory/'STEP.json').read_text()) if (directory/'STEP.json').exists() else {}
    expected = 20 if label=='smoke20' else 50 if label.startswith('smoke50') else 1000 if label=='s1' else 9000
    finite = durable.get('finite',False) and durable.get('step')==expected and not list(directory.glob('NONFINITE*'))
    steps = [int(x) for x in re.findall(r'Step\s+(\d+):',output)]
    result.update(oom=any(x in output.lower() for x in ['resource_exhausted','out of memory']),
        durable_step=durable.get('step'),expected_steps=expected,finite_recorded_metrics=finite,
        observed_last_logged_step=max(steps,default=None),objective_revision='obj14_tmask_20261101',
        status='COMPLETE' if result['exit_code']==0 and finite else 'FAILED')
    queue.atomic(directory/'TERMINAL.json',result)
    return result


queue.run_child = objective_child
queue.checkpoint_events = checkpoint_events


def run():
    launcher.verify()
    assert_old_queue_inactive()
    try:
        queue.run()
    except Exception:
        error = traceback.format_exc()
        queue.state('NEEDS_ATTENTION',error=error,objective_revision='obj14_tmask_20261101')
        queue.progress('CRAFT obj14 链路停止，失败原件保留：\n```\n'+error+'\n```')
        raise


def supervise():
    launcher.verify()
    assert_old_queue_inactive()
    queue.RUNTIME.mkdir(parents=True,exist_ok=True)
    with (queue.RUNTIME/'supervisor.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        for attempt in range(4):
            path = queue.RUNTIME/'CURRENT.json'
            current = json.loads(path.read_text()) if path.exists() else {}
            if current.get('phase') in ['NEEDS_ATTENTION','TRAINING_COMPLETE']:
                queue.atomic(queue.RUNTIME/'SUPERVISOR.json',dict(status='STOPPED_'+current['phase'],utc=queue.utc()))
                return
            with (queue.RUNTIME/f'queue_{attempt}_{time.time_ns()}.log').open('x') as log:
                child = subprocess.Popen(['/usr/bin/python3','-u','-B',str(Path(__file__)),'--run'],
                    stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT)
                who = queue.identity(child.pid)
                born = time.time()
                while child.poll() is None:
                    queue.atomic(queue.RUNTIME/'SUPERVISOR.json',dict(status='RUNNING',utc=queue.utc(),
                        owner=queue.identity(os.getpid()),child=who,attempt=attempt,objective_revision='obj14_tmask_20261101'))
                    current = json.loads(path.read_text()) if path.exists() else {}
                    from datetime import datetime
                    stamp = datetime.fromisoformat(current['utc']).timestamp() if current.get('utc') else born
                    if time.time()-max(born,stamp)>1200:
                        if queue.alive(who):os.kill(who['pid'],signal.SIGTERM)
                        child.wait(timeout=60)
                        break
                    time.sleep(20)
                if child.returncode==0:
                    queue.atomic(queue.RUNTIME/'SUPERVISOR.json',dict(status='COMPLETE',utc=queue.utc()))
                    return
        queue.atomic(queue.RUNTIME/'SUPERVISOR.json',dict(status='RESTART_LIMIT',utc=queue.utc()))
        queue.progress('CRAFT obj14 看门狗达到重启上限，需检查。')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    group = parser.add_mutually_exclusive_group()
    group.add_argument('--run',action='store_true')
    group.add_argument('--supervise',action='store_true')
    args = parser.parse_args()
    if args.supervise:supervise()
    elif args.run:run()
    else:print(json.dumps(launcher.plan(),indent=2))
