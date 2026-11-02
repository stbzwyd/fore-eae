"""Direct 8-GPU50 -> S1 -> full -> control; stop on any nonfinite leaf.

The failed single-GPU attempt is preserved and explicitly waived by the user's
November 2 decision. No failed training job is retried as a fresh experiment.
"""
import argparse
import datetime
import fcntl
import importlib.util
import json
import os
from pathlib import Path
import signal
import socket
import subprocess
import time
import traceback

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
PRIOR = ROOT/'training/craft_20261101_objective_fix'
spec = importlib.util.spec_from_file_location('craft_gpu_recovery_native_queue', ROOT/'training/craft_20261031/craft_queue.py')
q = importlib.util.module_from_spec(spec)
spec.loader.exec_module(q)
spec = importlib.util.spec_from_file_location('craft_gpu_recovery_launcher', HERE/'launch.py')
launcher = importlib.util.module_from_spec(spec)
spec.loader.exec_module(launcher)
q.HERE = HERE
q.RUNTIME = HERE/'runtime'
q.NAMES = dict(launcher.NAMES)
native_child = q.run_child
OUTBOX = PRIOR/'runtime/eval_requests'


def checkpoint_events():
    for stage, steps in [('full', 4000), ('full', 9000), ('control', 9000)]:
        cp = ROOT/'checkpoints/pi05_aloha_full_base'/q.NAMES[stage]/str(steps)
        event = OUTBOX/f'{stage}_{steps}.json'
        if not event.exists() and (cp/'_CHECKPOINT_METADATA').exists() and (cp/'params/_METADATA').exists():
            q.atomic(event, dict(status='READY_FOR_H20_DEV', objective_revision='obj14_tmask_20261101',
                checkpoint=str(cp), experiment=q.NAMES[stage], stage=stage, steps=steps, utc=q.utc(),
                required_baseline='motiona100_20261027_v2_push_s42', replicates=[0,1],
                dev='odd scene IDs + screen2', test_locked=True,
                service=str(ROOT/'eval/craft_serve_20261031.py'), recovery_runtime=str(q.RUNTIME)))
            q.progress(f'CRAFT obj14 {stage}/{steps} 完整保存；已写入现有H20中转outbox `{event.relative_to(ROOT)}`。等待SHA校验和dev评测。')


q.checkpoint_events = checkpoint_events


def finalize(label, receipt):
    directory = q.RUNTIME/'jobs'/label
    step_path = directory/'STEP.json'
    step = json.loads(step_path.read_text()) if step_path.exists() else {}
    expected = 50 if label.startswith('smoke50') else 1000 if label.startswith('s1') else 9000
    failures = sorted(directory.glob('NONFINITE*.json'))
    leaf_coverage = step.get('checked_leaves', 0) > 0 and all(
        group in step.get('groups', [])
        for group in ['params_before', 'opt_state_before', 'grads', 'updates', 'opt_state_after', 'params_after'])
    finite = step.get('finite') is True and step.get('step') == expected and not failures and leaf_coverage
    result = dict(receipt, expected_steps=expected, durable_step=step.get('step'),
        finite_recorded_metrics=finite, leaf_checks_required=True, leaf_coverage=leaf_coverage,
        nonfinite_records=[str(p) for p in failures],
        status='COMPLETE' if receipt.get('exit_code') == 0 and finite else 'FAILED')
    output = Path(result['log']).read_bytes().replace(b'\0', b'').decode(errors='replace')
    result['oom'] = any(x in output.lower() for x in ['resource_exhausted', 'out of memory'])
    first = directory/'TERMINAL_INITIAL.json'
    if not first.exists():
        q.atomic(first, receipt)
    q.atomic(directory/'TERMINAL.json', result)
    return result


def child(label, args, handles):
    os.environ['CRAFT_PROGRESS_PATH'] = str(q.RUNTIME/'jobs'/label/'STEP.json')
    return finalize(label, native_child(label, args, list(range(8)), handles))


def attention(reason):
    evidence = []
    for path in sorted((q.RUNTIME/'jobs').glob('*/NONFINITE*.json')):
        evidence.append(dict(path=str(path), report=json.loads(path.read_text())))
    q.state('NEEDS_ATTENTION', reason=reason, nonfinite=evidence)
    rendered = json.dumps([dict(path=e['path'], step=e['report'].get('step'),
        first_nonfinite_leaf=e['report'].get('first_nonfinite_leaf'),
        nonfinite_count=len(e['report'].get('nonfinite_leaves', [])),
        nonfinite_metrics=e['report'].get('nonfinite_metrics')) for e in evidence], ensure_ascii=False)
    q.progress('**NEEDS_ATTENTION — CRAFT 8卡链路停止。** '+reason+
        '\n\n首个非有限叶子及步数（若有）：`'+rendered+'`\n\n失败尝试完整保留，不自动重试NaN或继续正式训练。')


def assert_no_old_queue():
    for parent in [ROOT/'training/craft_20261031/runtime', PRIOR/'runtime']:
        for name in ['CURRENT.json', 'SUPERVISOR.json']:
            p = parent/name
            data = json.loads(p.read_text()) if p.exists() else {}
            for field in ['owner', 'child']:
                if data.get(field) and q.alive(data[field]):
                    raise RuntimeError('Another CRAFT controller is alive: '+str(p))


def run():
    launcher.verify()
    assert_no_old_queue()
    if socket.gethostname() != 'deepx-a100-40g-3':
        raise RuntimeError('Wrong training host')
    q.RUNTIME.mkdir(parents=True, exist_ok=True)
    with (q.RUNTIME/'queue.lock').open('a+') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX|fcntl.LOCK_NB)
        # Adopt a durable runner after controller-only failure; never duplicate it.
        for directory in sorted((q.RUNTIME/'jobs').glob('*')):
            if (directory/'TERMINAL.json').exists() or not (directory/'STARTED.json').exists():
                continue
            receipt = json.loads((directory/'STARTED.json').read_text())
            while q.alive(receipt['owner']):
                q.state('ADOPTING_'+directory.name, child=receipt['owner'])
                checkpoint_events()
                time.sleep(20)
            p = directory/'EXIT.json'
            if not p.exists():
                raise RuntimeError('Orphaned trainer without durable exit: '+str(directory))
            exit_record = json.loads(p.read_text())
            receipt.update(exit_code=exit_record['returncode'], recovered_from_durable_runner=True)
            finalize(directory.name, receipt)
        while True:
            policy = json.loads(q.POLICY.read_text())
            if not policy.get('training_drain', {}).get('enabled'):
                raise RuntimeError('CRAFT eval drain disabled')
            handles = q.acquire(list(range(8)))
            if handles:
                break
            cards, _, apps = q.gpu_snapshot()
            q.state('WAIT_ALL_GPU', cards=cards, compute_apps=apps)
            time.sleep(20)
        try:
            q.drain(started=True)
            k = 16
            r = child('smoke50_gpu1', ['--stage','full','--smoke','50'], handles)
            if r['status'] != 'COMPLETE' and r['oom'] and not r['nonfinite_records']:
                k = 8
                r = child('smoke50_k8_gpu1', ['--stage','full','--smoke','50','--aux-samples','8'], handles)
            if r['status'] != 'COMPLETE':
                raise RuntimeError('8 GPU 50-step smoke failed; no formal training')
            q.progress('CRAFT 8卡50步逐叶有限性检查通过，自动进入已批准S1→完整方法→瓶颈对照。')
            for stage in ['s1','full','control']:
                r = child(stage+'_gpu1', ['--stage',stage,'--aux-samples',str(k)], handles)
                if r['status'] != 'COMPLETE':
                    raise RuntimeError(stage+' training failed')
                checkpoint_events()
        finally:
            for handle in handles:
                handle.close()
        q.drain(started=False, enabled=False)
        q.state('TRAINING_COMPLETE')
        q.progress('CRAFT三段正式训练完成；H20 dev通过原outbox接续，行为结论待评测。')


def supervise():
    launcher.verify()
    assert_no_old_queue()
    q.RUNTIME.mkdir(parents=True, exist_ok=True)
    with (q.RUNTIME/'supervisor.lock').open('a+') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX|fcntl.LOCK_NB)
        for attempt in range(4):
            path = q.RUNTIME/'CURRENT.json'
            state = json.loads(path.read_text()) if path.exists() else {}
            if state.get('phase') in ['NEEDS_ATTENTION','TRAINING_COMPLETE']:
                q.atomic(q.RUNTIME/'SUPERVISOR.json', dict(status='STOPPED_'+state['phase'], utc=q.utc()))
                return
            with (q.RUNTIME/f'queue_{attempt}_{time.time_ns()}.log').open('x') as log:
                process = subprocess.Popen(['/usr/bin/python3','-u','-B',str(Path(__file__)),'--run'],
                    stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT)
                identity = q.identity(process.pid)
                born = time.time()
                while process.poll() is None:
                    q.atomic(q.RUNTIME/'SUPERVISOR.json', dict(status='RUNNING', utc=q.utc(),
                        owner=q.identity(os.getpid()), child=identity, attempt=attempt))
                    state = json.loads(path.read_text()) if path.exists() else {}
                    stamp = datetime.datetime.fromisoformat(state['utc']).timestamp() if state.get('utc') else born
                    if time.time()-max(born,stamp)>1200:
                        q.progress('**NEEDS_ATTENTION — CRAFT队列心跳超过20分钟。** 仅重启控制器并收养现有runner，不杀训练进程。')
                        if q.alive(identity):
                            os.kill(identity['pid'], signal.SIGTERM)
                        process.wait(timeout=60)
                        break
                    time.sleep(20)
                if process.returncode == 0:
                    q.atomic(q.RUNTIME/'SUPERVISOR.json',dict(status='COMPLETE',utc=q.utc()))
                    return
        attention('Controller restart limit reached')
        q.atomic(q.RUNTIME/'SUPERVISOR.json',dict(status='RESTART_LIMIT',utc=q.utc()))


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    group = p.add_mutually_exclusive_group()
    group.add_argument('--run', action='store_true')
    group.add_argument('--supervise', action='store_true')
    a = p.parse_args()
    try:
        if a.run:
            run()
        elif a.supervise:
            supervise()
        else:
            print('Direct 8-GPU smoke50 -> S1 -> full -> control; single smoke waived by decision')
    except Exception:
        attention(traceback.format_exc())
        raise
