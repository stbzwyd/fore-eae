"""Finite small-data pilots. Expanded training has priority at stage boundaries.

This controller never stops an existing GPU worker. A stopped/restarted CPU
controller adopts its durable runner; actual training failures are retained and
skip only that arm's dependent stages. No GPU is reserved while waiting.
"""
import argparse
import datetime
import fcntl
import importlib.util
import json
import math
import os
from pathlib import Path
import signal
import socket
import subprocess
import sys
import tempfile
import time

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
RUNTIME = HERE/'runtime'
SCALE = ROOT/'training/scaleup_20261104'
HOST = 'deepx-a100-40g-3'
sys.path.insert(0, str(ROOT/'eval/gpu_pool_20261104'))
import admission

spec = importlib.util.spec_from_file_location('small_pilot_queue_core', ROOT/'training/craft_20261031/craft_queue.py')
core = importlib.util.module_from_spec(spec)
spec.loader.exec_module(core)
core.HERE = HERE
core.RUNTIME = RUNTIME
ARMS = ('m2', 'weighted')
STAGES = ('smoke50', 's1', 'main')
EXPECTED = {'smoke50': 50, 's1': 1000, 'main': 4000}
FINAL = {'COMPLETE', 'COMPLETE_WITH_FAILURES', 'NEEDS_ATTENTION'}


def read(path):
    return json.loads(Path(path).read_text()) if Path(path).exists() else {}


def metrics_path(arm, stage):
    suffix = 's1_smoke50' if stage == 'smoke50' else stage
    return RUNTIME/'metrics'/f'{arm}_{suffix}'/'STEP.json'


def checkpoint_path(arm, stage):
    return ROOT/'checkpoints/pi05_aloha_full_base'/f'small_20261105_{arm}_{stage}_s42'/str(EXPECTED[stage])


def scale_has_priority():
    """Only a ready, unfinished expanded training chain blocks a new pilot stage."""
    manifest = read(SCALE/'DATA_MANIFEST.json')
    if not manifest.get('cf_demos'):
        return True, 'Missing expanded manifest; cannot determine priority'
    ready = read(Path(manifest['cf_demos'])/'DATA_READY.json')
    is_ready = ready.get('status') == 'READY' and ready.get('cf_path') == manifest['cf_demos']
    complete = read(SCALE/'runtime/EVAL_READY.json').get('status') == 'EVAL_READY'
    return is_ready and not complete, str(Path(manifest['cf_demos'])/'DATA_READY.json')


def acquire():
    priority, _ = scale_has_priority()
    if priority or not admission.decision(host_key='a100-3')['allowed']:
        return None
    handles = core.acquire(list(range(8)))
    if handles is None:
        return None
    try:
        priority, _ = scale_has_priority()
        if priority or not admission.decision(host_key='a100-3')['allowed']:
            for handle in handles:
                handle.close()
            return None
        return handles
    except BaseException:
        for handle in handles:
            handle.close()
        raise


def accept(arm, stage, result):
    """Exit zero alone is insufficient: the requested optimizer updates must exist."""
    metrics = read(metrics_path(arm, stage))
    problems = []
    if result.get('status') != 'COMPLETE' or result.get('exit_code') != 0:
        problems.append('trainer_failed')
    if metrics.get('step') != EXPECTED[stage]:
        problems.append('actual_step_does_not_match_requested_step')
    if metrics.get('finite') is not True:
        problems.append('missing_or_nonfinite_final_metric_record')
    for name, value in metrics.get('metrics', {}).items():
        if not isinstance(value, (int, float)) or not math.isfinite(value):
            problems.append('nonfinite_metric:'+name)
    if metrics_path(arm, stage).parent.exists() and any(metrics_path(arm, stage).parent.glob('NONFINITE_LEAVES_STEP_*.json')):
        problems.append('nonfinite_update_receipt_present')
    cp = None if stage == 'smoke50' else checkpoint_path(arm, stage)
    if cp is not None and not all((cp/name).exists() for name in ('_CHECKPOINT_METADATA', 'params/_METADATA')):
        problems.append('formal_checkpoint_not_complete')
    receipt = dict(status='PASS' if not problems else 'FAIL', arm=arm, stage=stage,
                   expected_steps=EXPECTED[stage], actual_steps=metrics.get('step'),
                   finite=metrics.get('finite'), problems=problems,
                   metrics=str(metrics_path(arm, stage)), checkpoint=str(cp) if cp else None,
                   utc=core.utc())
    core.atomic(RUNTIME/'jobs'/f'{arm}_{stage}'/'ACCEPTANCE.json', receipt)
    return receipt


def checkpoint_events():
    for arm in ARMS:
        accepted = read(RUNTIME/'jobs'/f'{arm}_main'/'ACCEPTANCE.json')
        event = RUNTIME/'eval_requests'/f'{arm}_5000_EVAL_READY.json'
        if accepted.get('status') != 'PASS' or event.exists():
            continue
        core.atomic(event, dict(status='EVAL_READY', created_utc=core.utc(), arm=arm,
            checkpoint=str(checkpoint_path(arm, 'main')), training_seed=42,
            stage_steps=4000, total_steps=5000,
            experiment=f'small_20261105_{arm}_main_s42',
            service=str(HERE/'serve.py'), service_args=['--arm', arm, '--variant', 'check'],
            selection='first', same_machine_same_batch=True, trained_check_head=False,
            required_baseline='craft_20261101_obj14_fmonly_s42/4000',
            baseline_checkpoint=str(ROOT/'checkpoints/pi05_aloha_full_base/craft_20261101_obj14_fmonly_s42/4000'),
            baseline_description='matched small-data 32+32 split-query bottleneck s42; 1000+4000 updates',
            evaluation='E0 all panels and E1; raw counts, preserve original protocol',
            accepted_training_receipt=str(RUNTIME/'jobs'/f'{arm}_main'/'ACCEPTANCE.json')))


core.checkpoint_events = checkpoint_events


def recover(label):
    directory = RUNTIME/'jobs'/label
    terminal = directory/'TERMINAL.json'
    started = read(directory/'STARTED.json')
    if terminal.exists() or not started:
        return read(terminal)
    while core.alive(started.get('owner', {})):
        core.state('ADOPTING_'+label, child=started['owner'])
        checkpoint_events()
        time.sleep(20)
    exit_record = read(directory/'EXIT.json')
    output = Path(started['log']).read_text(errors='replace')
    finite = not bool(core.re.search(r'(?:loss|grad_norm|craft_[a-z_]+)\s*[=:]\s*(?:nan|[+-]?inf)\b', output, core.re.I))
    rc = exit_record.get('returncode')
    result = dict(started, status='COMPLETE' if rc == 0 and finite else 'FAILED',
                  exit_code=rc, finite_logged_metrics=finite,
                  recovered_from_durable_runner=True, finished_utc=core.utc(),
                  missing_durable_exit=not bool(exit_record))
    core.atomic(terminal, result)
    return result


def skip_dependent(arm, failed_stage):
    for stage in STAGES[STAGES.index(failed_stage)+1:]:
        path = RUNTIME/'jobs'/f'{arm}_{stage}'/'TERMINAL.json'
        if not path.exists():
            core.atomic(path, dict(status='SKIPPED_DEPENDENCY', depends_on=f'{arm}_{failed_stage}',
                                   arm=arm, stage=stage, utc=core.utc()))


def run():
    if (HERE/'A100_RETIRED.json').exists():
        core.state('MOVED_TO_H20', reason='claude-cleanup-m2-moda-20261105')
        return
    if socket.gethostname() != HOST:
        raise RuntimeError('Small pilot queue is restricted to A100-3')
    RUNTIME.mkdir(parents=True, exist_ok=True)
    with (RUNTIME/'queue.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        failures = []
        for arm in ARMS:
            for stage in STAGES:
                label = f'{arm}_{stage}'
                result = recover(label)
                if not result:
                    while True:
                        priority, receipt = scale_has_priority()
                        if priority:
                            core.state('WAIT_EXPANDED_TRAINING_PRIORITY', job=label, data_receipt=receipt)
                            time.sleep(20)
                            continue
                        handles = acquire()
                        if handles is None:
                            window = admission.decision(host_key='a100-3')
                            core.state('WAIT_ALL8_FREE' if window['allowed'] else window['reason'],
                                       job=label, admission=window)
                            time.sleep(20)
                            continue
                        break
                    try:
                        args = ['--arm', arm, '--stage', 's1' if stage == 'smoke50' else stage,
                                '--fsdp-devices', '8']
                        if stage == 'smoke50':
                            args += ['--smoke-steps', '50']
                        os.environ['CRAFT_PROGRESS_PATH'] = str(metrics_path(arm, stage))
                        result = core.run_child(label, args, list(range(8)), handles)
                    finally:
                        for handle in handles:
                            handle.close()
                if result.get('status') == 'SKIPPED_DEPENDENCY':
                    break
                accepted = accept(arm, stage, result)
                if accepted['status'] != 'PASS':
                    failures.append(label)
                    skip_dependent(arm, stage)
                    core.progress(f'小数据探索 {label} 未完成有效训练；保留失败，跳过本臂后续阶段，继续另一臂。')
                    break
                checkpoint_events()
        core.state('COMPLETE_WITH_FAILURES' if failures else 'COMPLETE', failures=failures,
                   arms=list(ARMS), eval_requests=str(RUNTIME/'eval_requests'))


def supervise(max_restarts=3):
    """Finite CPU-only restarts. Workers/leases survive and are adopted."""
    if (HERE/'A100_RETIRED.json').exists():
        return 'MOVED_TO_H20'
    RUNTIME.mkdir(parents=True, exist_ok=True)
    command = ['/usr/bin/python3', '-u', '-B', str(HERE/'finite_queue.py'), '--run']
    with (RUNTIME/'supervisor.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        previous = read(RUNTIME/'CONTROLLER.json')
        restarts = int(previous.get('restart_count', 0))
        child = None
        owner = previous.get('owner', {}) if previous.get('command') == command else {}
        if not core.alive(owner):
            owner = {}
            if previous:
                restarts += 1
        while True:
            phase = read(RUNTIME/'CURRENT.json').get('phase')
            if phase in FINAL:
                return phase
            if restarts > max_restarts:
                core.state('NEEDS_ATTENTION', reason='CPU controller recovery budget exhausted; GPU workers preserved')
                return 'NEEDS_ATTENTION'
            if not owner:
                path = RUNTIME/f'controller_{restarts}_{time.time_ns()}.log'
                with path.open('x') as log:
                    child = subprocess.Popen(command, cwd=ROOT, stdin=subprocess.DEVNULL,
                                             stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
                owner = core.identity(child.pid)
                born = time.time()
                core.atomic(RUNTIME/'CONTROLLER.json', dict(owner=owner, command=command, started_epoch=born,
                    restart_count=restarts, log=str(path), utc=core.utc()))
            else:
                born = float(previous.get('started_epoch', time.time()))
            while core.alive(owner):
                if child is not None and child.poll() is not None:
                    break
                current = read(RUNTIME/'CURRENT.json')
                core.atomic(RUNTIME/'SUPERVISOR.json', dict(status='RUNNING', owner=core.identity(os.getpid()),
                    child=owner, restart_count=restarts, utc=core.utc()))
                if current.get('phase') in FINAL:
                    return current['phase']
                stamp = born
                if current.get('owner') == owner and current.get('utc'):
                    stamp = max(born, datetime.datetime.fromisoformat(current['utc']).timestamp())
                if time.time()-stamp > 1200:
                    if core.alive(owner):
                        os.kill(owner['pid'], signal.SIGTERM)
                    deadline = time.monotonic()+30
                    while core.alive(owner) and time.monotonic() < deadline:
                        if child is not None:
                            child.poll()
                        time.sleep(.2)
                    if core.alive(owner):
                        core.state('NEEDS_ATTENTION', reason='CPU controller did not exit; workers preserved')
                        return 'NEEDS_ATTENTION'
                    break
                time.sleep(20)
            if child is not None:
                child.poll()
            restarts += 1
            owner = {}
            child = None


def cpu_check():
    """Small state-machine tests; no CUDA imports, remote calls, or live PID signals."""
    global RUNTIME, SCALE, ROOT
    from unittest.mock import patch
    checks = []
    parent = HERE/'cpu_checks'
    parent.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(dir=parent) as tmp:
        original = RUNTIME, SCALE, ROOT
        RUNTIME = Path(tmp)/'runtime'
        SCALE = Path(tmp)/'scale'
        ROOT = Path(tmp)/'root'
        cf = Path(tmp)/'cf'
        core.atomic(SCALE/'DATA_MANIFEST.json', {'cf_demos':str(cf)})
        try:
            assert scale_has_priority()[0] is False
            core.atomic(cf/'DATA_READY.json', {'status':'READY','cf_path':str(cf)})
            assert scale_has_priority()[0] is True
            core.atomic(SCALE/'runtime/EVAL_READY.json', {'status':'EVAL_READY'})
            assert scale_has_priority()[0] is False
            checks.append('ready expanded training gets priority, completed training releases it')
            class Handle:
                closed=False
                def close(self): self.closed=True
            h=Handle()
            with patch(__name__+'.scale_has_priority', side_effect=[(False,''),(True,'')]), \
                 patch.object(admission,'decision',return_value={'allowed':True}), \
                 patch.object(core,'acquire',return_value=[h]):
                assert acquire() is None and h.closed
            checks.append('priority changes after GPU acquisition release all leases')
            with patch.object(admission,'decision',return_value={'allowed':False}), \
                 patch.object(core,'acquire',side_effect=AssertionError('GPU queried')):
                assert acquire() is None
            checks.append('closed per-host policy never touches GPUs')
            core.atomic(metrics_path('m2','smoke50'), {'step':50,'finite':True,'metrics':{'loss':.1}})
            good={'status':'COMPLETE','exit_code':0}
            assert accept('m2','smoke50',good)['status']=='PASS'
            core.atomic(metrics_path('m2','smoke50'), {'step':49,'finite':True,'metrics':{'loss':.1}})
            assert accept('m2','smoke50',good)['status']=='FAIL'
            core.atomic(metrics_path('m2','smoke50'), {'step':50,'finite':False,'metrics':{'loss':'nan'}})
            assert accept('m2','smoke50',good)['status']=='FAIL'
            checks.append('smoke requires exact updates and finite metrics')
            skip_dependent('m2','smoke50')
            assert read(RUNTIME/'jobs/m2_main/TERMINAL.json')['status']=='SKIPPED_DEPENDENCY'
            assert not (RUNTIME/'jobs/weighted_main/TERMINAL.json').exists()
            checks.append('training failure skips only that arm, not the other arm')
            d=RUNTIME/'jobs/weighted_smoke50'
            core.atomic(d/'STARTED.json',{'owner':{'pid':999999999,'start_ticks':0},'log':str(d/'log')})
            (d/'log').write_text('loss=0.1\n')
            core.atomic(d/'EXIT.json',{'returncode':0})
            with patch.object(core,'alive',return_value=False):
                assert recover('weighted_smoke50')['status']=='COMPLETE'
            checks.append('durable exit is adopted without launching another trainer')
            core.atomic(RUNTIME/'jobs/m2_main/ACCEPTANCE.json',{'status':'PASS'})
            checkpoint_events()
            event=read(RUNTIME/'eval_requests/m2_5000_EVAL_READY.json')
            assert event['stage_steps']==4000 and event['total_steps']==5000
            assert not (RUNTIME/'eval_requests/weighted_5000_EVAL_READY.json').exists()
            checks.append('only accepted formal main4000 emits an evaluation request')
        finally:
            RUNTIME, SCALE, ROOT = original
    receipt=dict(status='PASS', checks=checks, gpu_started=False, processes_signalled=False, utc=core.utc())
    core.atomic(HERE/'QUEUE_CPU_CHECK.json', receipt)
    print(json.dumps(receipt, indent=2))


if __name__ == '__main__':
    parser=argparse.ArgumentParser()
    modes=parser.add_mutually_exclusive_group()
    modes.add_argument('--run',action='store_true')
    modes.add_argument('--supervise',action='store_true')
    modes.add_argument('--cpu-check',action='store_true')
    args=parser.parse_args()
    if args.cpu_check:
        cpu_check()
    elif args.supervise:
        supervise()
    elif args.run:
        try:
            run()
        except Exception as error:
            core.state('RECOVERABLE_CONTROLLER', error=repr(error))
            raise
    else:
        print(json.dumps(dict(status='PREPARED_NOT_STARTED', host=HOST, all8_free=True,
            arms=list(ARMS), stages=EXPECTED, priority='expanded data ready => expanded training first',
            admission=admission.decision(host_key='a100-3'), entry='finite_queue.py --supervise'),indent=2))
