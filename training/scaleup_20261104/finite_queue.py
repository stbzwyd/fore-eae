"""Finite matched scale-up chain, explicit --run; waiting never reserves GPUs.

Reuse the existing GPU locks, PID ownership and durable trainer runner. Do not
cancel other jobs, change the active evaluator, or make research decisions.
"""
import argparse
import datetime
import fcntl
import importlib.util
import json
import os
from pathlib import Path
import socket
import signal
import subprocess
import sys
import time

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
sys.path.insert(0, str(ROOT/'eval/gpu_pool_20261104'))
import admission
RUNTIME=HERE/'runtime'
SELECTED_ARM=None
spec=importlib.util.spec_from_file_location('scale_existing_queue',ROOT/'training/craft_20261031/craft_queue.py')
core=importlib.util.module_from_spec(spec)
spec.loader.exec_module(core)
core.HERE=HERE; core.RUNTIME=RUNTIME
if socket.gethostname().startswith('dsw-'):
    def shared_progress(message):
        journal=Path('/data/yandong.wang/workspace/fore/h20_shared_20261104/validation/scaleup_20261104')
        journal.mkdir(parents=True,exist_ok=True)
        with (journal/'events.lock').open('a') as lock:
            fcntl.flock(lock,fcntl.LOCK_EX)
            with (journal/'EVENTS.jsonl').open('a') as out:out.write(json.dumps(dict(utc=core.utc(),host=socket.gethostname(),message=message),ensure_ascii=False)+'\n')
    core.progress=shared_progress

NAMES={a:f'scaleup_20261104_{label}_s42' for a,label in [('fm','plain'),('bottleneck','bottleneck')]}
JOBS=[(f'{arm}_{stage}', ['--arm',arm,'--stage','s1' if stage=='smoke50' else stage,
                        *(['--smoke-steps','50'] if stage=='smoke50' else [])])
      for arm in ('bottleneck', 'fm') for stage in ('smoke50','s1','main')]
EVAL_RUNTIME=ROOT/'validation/scaleup_20261104/runtime'
TERMINAL_PHASES={'TRAINING_COMPLETE','ARM_COMPLETE','FAILED','NEEDS_ATTENTION','EVAL_HANDOFF_ACCEPTED','HANDOFF_TIMEOUT'}


def read(path):
    return json.loads(Path(path).read_text()) if Path(path).exists() else {}


def checkpoint_base():
    if socket.gethostname().startswith('dsw-'):
        return Path('/data/yandong.wang/workspace/fore/h20_shared_20261104/checkpoints/pi05_aloha_full_base')
    return ROOT/'checkpoints/pi05_aloha_full_base'


def checkpoint_events():
    for arm,name in NAMES.items():
        cp=checkpoint_base()/name/'9000'
        path=RUNTIME/'eval_requests'/f'{arm}_10000_EVAL_READY.json'
        if ((cp/'_CHECKPOINT_METADATA').exists() and (cp/'params/_METADATA').exists()
                and not path.exists()):
            core.atomic(path,dict(status='EVAL_READY',created_utc=core.utc(),
                arm=arm,experiment=name,checkpoint=str(cp),training_seed=42,total_steps=10000,
                stage_steps=9000,service=str(HERE/'serve_scale.py'),
                service_args=['--interface','raw_prefix' if arm=='fm' else 'bottleneck','--variant','check'],
                selection='first',trained_check_head=False,
                paired_experiments=list(NAMES.values()),same_machine_same_batch=True,
                eval_plan=str(ROOT/'validation/scaleup_20261104/EVAL_PLAN.json'),
                model_registry=str(ROOT/'validation/scaleup_20261104/MODEL_REGISTRY_SCALEUP.json'),
                intermediate5000='progress/recovery only, not automatic full evaluation'))
            core.progress(f'扩大训练 {name} 总10000步 checkpoint 已完成；评测待派发 `{path.relative_to(ROOT)}`。')


def aggregate_eval_ready():
    receipts={arm:read(RUNTIME/'eval_requests'/f'{arm}_10000_EVAL_READY.json') for arm in NAMES}
    if not all(v.get('status')=='EVAL_READY' for v in receipts.values()):
        raise RuntimeError('Both final checkpoint receipts must exist before evaluation handoff')
    path=RUNTIME/'EVAL_READY.json'
    if not path.exists():
        core.atomic(path,dict(status='EVAL_READY',utc=core.utc(),drain_owner='scaleup_20261104',
            completed_arms=['plain','bottleneck'],total_steps=10000,training_seed=42,
            checkpoints={'plain':receipts['fm']['checkpoint'],'bottleneck':receipts['bottleneck']['checkpoint']},
            experiments=NAMES,models=str(ROOT/'validation/scaleup_20261104/MODEL_REGISTRY_SCALEUP.json'),
            eval_plan=str(ROOT/'validation/scaleup_20261104/EVAL_PLAN.json'),
            acknowledgment=str(EVAL_RUNTIME/'TRAIN_HANDOFF_ACK.json'),handoff_timeout_seconds=1200))
    return path


core.checkpoint_events=checkpoint_events


def data_ready():
    manifest=json.loads((HERE/'DATA_MANIFEST.json').read_text())
    p=Path(manifest['cf_demos'])/'DATA_READY.json'
    if not p.exists(): return False,str(p)
    d=json.loads(p.read_text())
    return d.get('status')=='READY' and d.get('cf_path')==manifest['cf_demos'],str(p)


def training_held(arm=None):
    decision = read(HERE/'TRAINING_HOLD.json')
    if decision.get('status') == 'WAIT_USER_DECISION':
        return True
    if decision.get('status') == 'BOTTLENECK_RELEASED_PLAIN_DEFERRED':
        if arm == 'bottleneck':
            return False
        # User approved plain after the bottleneck, without changing its recipe.
        return read(RUNTIME/'jobs/bottleneck_main/TERMINAL.json').get('status') != 'COMPLETE'
    return False


def recover(label):
    directory=RUNTIME/'jobs'/label
    terminal=directory/'TERMINAL.json'
    started=directory/'STARTED.json'
    if terminal.exists() or not started.exists(): return
    receipt=json.loads(started.read_text())
    while core.alive(receipt['owner']):
        core.state('ADOPTING_'+label,child=receipt['owner'])
        checkpoint_events();time.sleep(20)
    exit_path=directory/'EXIT.json'
    if not exit_path.exists():
        raise RuntimeError('Previous trainer ended without durable exit; retained for diagnosis: '+str(directory))
    ex=json.loads(exit_path.read_text())
    log=Path(receipt['log']).read_text(errors='replace')
    finite=not bool(core.re.search(r'(?:loss|grad_norm|craft_[a-z_]+)\s*[=:]\s*(?:nan|[+-]?inf)\b',log,core.re.I))
    core.atomic(terminal,dict(receipt,status='COMPLETE' if ex['returncode']==0 and finite else 'FAILED',
        exit_code=ex['returncode'],finite_logged_metrics=finite,recovered_from_durable_runner=True,
        finished_utc=core.utc()))


def acquire_nightly(gpus, arm=None):
    """Only new GPU leases are time-gated; adopted trainers keep running."""
    if training_held(arm) or not admission.allow_new_work():
        return None
    handles = core.acquire(gpus)
    if handles is not None and (training_held(arm) or not admission.allow_new_work()):
        for handle in handles:
            handle.close()
        return None
    return handles


def run():
    if SELECTED_ARM is None and socket.gethostname()!='deepx-a100-40g-3':
        raise ValueError('This finite queue is scoped to A100-3 only')
    RUNTIME.mkdir(parents=True,exist_ok=True)
    lock=(RUNTIME/'queue.lock').open('a')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    core.progress('扩大训练有限队列已启动；等合并 CF 的 DATA_READY 和 A100-3 全8卡空闲，不占用当前 AUX03 的卡。')
    for label,args in JOBS:
        arm = args[args.index('--arm')+1]
        recover(label)
        terminal=RUNTIME/'jobs'/label/'TERMINAL.json'
        if terminal.exists():
            result=json.loads(terminal.read_text())
            if result['status']!='COMPLETE':
                raise RuntimeError('Existing failed attempt retained: '+str(terminal))
            checkpoint_events();continue
        while True:
            if training_held(arm):
                ready,receipt=data_ready()
                core.state('WAIT_USER_DECISION',job=label,data_ready=ready,ready_receipt=receipt,
                           hold=str(HERE/'TRAINING_HOLD.json'))
                time.sleep(30);continue
            ready,receipt=data_ready()
            if not ready:
                core.state('WAIT_DATA',job=label,ready_receipt=receipt)
                time.sleep(30);continue
            locks=acquire_nightly(list(range(8)), arm)
            if locks is None:
                window=admission.decision()
                core.state('WAIT_ALL8_FREE' if window['allowed'] else 'WAIT_NIGHT_WINDOW',
                           job=label, admission=window)
                time.sleep(30);continue
            break
        try:
            if SELECTED_ARM is None:
                from queue_data import drain
                drain(True, enabled=True)
            result=core.run_child(label,args,list(range(8)),locks)
        finally:
            for handle in locks:handle.close()
        if result['status']!='COMPLETE':
            raise RuntimeError('Trainer failed; retained logs and stopped dependent stages: '+label)
        checkpoint_events()
    if SELECTED_ARM is not None:
        checkpoint_events()
        core.state('ARM_COMPLETE',arm=SELECTED_ARM,hostname=socket.gethostname(),
                   checkpoint=str(checkpoint_base()/NAMES[SELECTED_ARM]/'9000'),
                   total_steps=10000,other_arm_does_not_block_evaluation=True)
        core.progress(f'扩大训练独立臂 {SELECTED_ARM} 完成，总10000步；最终checkpoint就绪，可单独评测，不等待另一训练臂。')
        return
    ready=aggregate_eval_ready()
    from queue_data import drain
    drain(False, enabled=True)
    core.state('TRAINING_COMPLETE',experiments=NAMES,eval_ready=str(ready),
               handoff='WAIT_EVAL_ACK',drain_owner='scaleup_20261104')
    core.progress('扩大训练两臂完成，总10000步各一个最终模型；聚合EVAL_READY已发出，保留本批drain交给评测。看门狗等待评测ACK，20分钟未接管则明确告警并释放drain。')


def active_owned_training():
    rows=[]
    for path in (RUNTIME/'jobs').glob('*/STARTED.json'):
        receipt=read(path)
        if (path.parent/'EXIT.json').exists():continue
        if core.alive(receipt.get('owner',{})):
            rows.append(dict(directory=str(path.parent),receipt=receipt))
    return rows


def release_drain():
    if SELECTED_ARM is not None:
        return False
    from queue_data import drain
    return drain(False, enabled=False)


def stop_owned_training():
    # Only on watchdog exhaustion; leave runner alive to write its durable exit.
    for row in active_owned_training():
        trainer=read(Path(row['directory'])/'TRAINER_PID.json')
        if not trainer:continue
        try:
            argv=Path('/proc',str(trainer['pid']),'cmdline').read_bytes().decode().split('\0')[:-1]
            if argv!=trainer['argv']:continue
            os.kill(trainer['pid'],signal.SIGTERM)
            core.progress(f'训练控制器恢复超限，仅停止本批核实过的训练PID {trainer["pid"]}；runner继续保存退出状态。')
        except ProcessLookupError:pass


def watchdog_loop(command=None, *, poll_seconds=20, stale_seconds=1200, max_restarts=3):
    """Restart ONLY the controller. Durable runner/trainers are adopted by run()."""
    command=command or ['/usr/bin/python3','-u','-B',str(HERE/'finite_queue.py'),'--run',
                       *(['--arm',SELECTED_ARM] if SELECTED_ARM is not None else [])]
    RUNTIME.mkdir(parents=True,exist_ok=True)
    with (RUNTIME/'supervisor.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        previous=read(RUNTIME/'CONTROLLER.json')
        restarts=int(previous.get('restart_count',0))
        current=read(RUNTIME/'CURRENT.json')
        if current.get('phase') in TERMINAL_PHASES:return current['phase']
        child=None
        if previous.get('command')==command and core.alive(previous.get('owner',{})):
            who=previous['owner'];born=float(previous['started_epoch'])
            core.progress(f'训练看门狗收养现有控制器 PID {who["pid"]}；不新开训练。')
        else:
            who=None
            if previous:restarts+=1
        while True:
            if restarts>max_restarts:
                core.atomic(RUNTIME/'SUPERVISOR.json',dict(status='NEEDS_ATTENTION',utc=core.utc(),
                    restart_count=restarts-1,reason='Controller restart budget exhausted'))
                return 'NEEDS_ATTENTION'
            if who is None:
                log=RUNTIME/f'controller_{restarts}_{time.time_ns()}.log'
                with log.open('x') as stream:
                    child=subprocess.Popen(command,stdin=subprocess.DEVNULL,stdout=stream,stderr=subprocess.STDOUT,
                        cwd=ROOT,start_new_session=True)
                who=core.identity(child.pid);born=time.time()
                core.atomic(RUNTIME/'CONTROLLER.json',dict(owner=who,command=command,started_epoch=born,
                    restart_count=restarts,log=str(log),utc=core.utc()))
            while core.alive(who):
                if child is not None and child.poll() is not None:break
                current=read(RUNTIME/'CURRENT.json')
                core.atomic(RUNTIME/'SUPERVISOR.json',dict(status='RUNNING',owner=core.identity(os.getpid()),
                    child=who,restart_count=restarts,utc=core.utc()))
                if current.get('phase') in TERMINAL_PHASES:return current['phase']
                stamp=born
                if current.get('owner')==who and current.get('utc'):
                    stamp=max(born,datetime.datetime.fromisoformat(current['utc']).timestamp())
                if time.time()-stamp>stale_seconds:
                    core.progress(f'训练控制器心跳超过{stale_seconds:g}秒；仅重启控制器，保留并收养durable trainer。')
                    if core.alive(who):os.kill(who['pid'],signal.SIGTERM)
                    deadline=time.monotonic()+30
                    while core.alive(who) and time.monotonic()<deadline:
                        if child is not None:child.poll()
                        time.sleep(min(poll_seconds,.2))
                    if core.alive(who):
                        return 'NEEDS_ATTENTION'
                    break
                time.sleep(poll_seconds)
            if child is not None:child.poll()
            current=read(RUNTIME/'CURRENT.json')
            if current.get('phase') in TERMINAL_PHASES:return current['phase']
            restarts+=1;who=None;child=None
            if restarts<=max_restarts:
                core.progress(f'训练控制器已退出，执行第{restarts}/{max_restarts}次恢复；已完成/失败训练不重跑。')


def wait_eval_handoff(*, timeout_seconds=1200, poll_seconds=20):
    ready=read(RUNTIME/'EVAL_READY.json')
    born=datetime.datetime.fromisoformat(ready['utc']).timestamp()
    while True:
        ack=read(EVAL_RUNTIME/'TRAIN_HANDOFF_ACK.json')
        if ack.get('status')=='ACCEPTED' and ack.get('owner')=='scaleup_20261104':
            core.state('EVAL_HANDOFF_ACCEPTED',eval_ack=str(EVAL_RUNTIME/'TRAIN_HANDOFF_ACK.json'))
            core.atomic(RUNTIME/'SUPERVISOR.json',dict(status='COMPLETE',utc=core.utc(),handoff='ACCEPTED'))
            core.progress('训练完成；评测已确认接管本批drain，看门狗正常退出。')
            return 'EVAL_HANDOFF_ACCEPTED'
        if time.time()-born>=timeout_seconds:
            release_drain()
            core.state('HANDOFF_TIMEOUT',eval_ready=str(RUNTIME/'EVAL_READY.json'),
                reason='Evaluation did not acknowledge within20min; own drain released, weights preserved')
            core.atomic(RUNTIME/'SUPERVISOR.json',dict(status='HANDOFF_TIMEOUT',utc=core.utc()))
            core.progress('训练已完成，但评测20分钟未接管；已释放本批drain并保留EVAL_READY，后续评测可在空卡锁内重新接管。')
            return 'HANDOFF_TIMEOUT'
        core.atomic(RUNTIME/'SUPERVISOR.json',dict(status='WAIT_EVAL_ACK',utc=core.utc(),
            deadline_epoch=born+timeout_seconds,eval_ready=str(RUNTIME/'EVAL_READY.json')))
        time.sleep(poll_seconds)


def supervise():
    outcome=watchdog_loop()
    if outcome=='TRAINING_COMPLETE':
        return wait_eval_handoff()
    if outcome=='NEEDS_ATTENTION':
        stop_owned_training();release_drain()
        core.state('NEEDS_ATTENTION',reason='Controller stalled or exceeded3 recovery attempts; see SUPERVISOR.json')
        core.progress('扩大训练控制器恢复失败；已停止本批可核实的训练进程并释放本owner drain。日志与全部checkpoint保留。')
    elif outcome=='FAILED':
        # A real trainer failure is never retrained just to make the test pass.
        release_drain()
    return outcome


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--arm',choices=['fm','bottleneck'],help='One whole arm bound to one idle eight-GPU host')
    modes=p.add_mutually_exclusive_group()
    modes.add_argument('--run',action='store_true')
    modes.add_argument('--supervise',action='store_true')
    a=p.parse_args()
    if a.arm:
        SELECTED_ARM=a.arm
        RUNTIME=HERE/'runtime/arms'/a.arm
        core.RUNTIME=RUNTIME
        JOBS=[j for j in JOBS if j[1][j[1].index('--arm')+1]==a.arm]
        def host_acquire(gpus):
            handles=[]
            try:
                lock_root=Path('/data/yandong.wang/workspace/fore/h20_shared_20261104') if socket.gethostname().startswith('dsw-') else ROOT
                paths=[lock_root/'validation/gpu_pool_20261104/host_gpu_locks'/socket.gethostname()/f'gpu{g}.lock' for g in gpus]
                if socket.gethostname()=='deepx-a100-40g-3':
                    paths += [ROOT/'validation/recovery_20261026'/f'gpu{g}.lock' for g in gpus]
                elif socket.gethostname().startswith('deepx-a100-'):
                    paths += [ROOT/'validation/a100_pool_20261104/locks'/socket.gethostname()/f'gpu{g}.lock' for g in gpus]
                for path in paths:
                    path.parent.mkdir(parents=True,exist_ok=True)
                    handle=path.open('a');handles.append(handle)
                    fcntl.flock(handle,fcntl.LOCK_EX|fcntl.LOCK_NB)
                cards,busy,_=core.gpu_snapshot()
                if any(cards[g][1] in busy or int(cards[g][3])>256 or int(cards[g][2])<70000 for g in gpus):
                    raise BlockingIOError('GPU occupied or too small')
                return handles
            except BlockingIOError:
                for handle in handles:handle.close()
                return None
            except Exception:
                for handle in handles:handle.close()
                raise
        core.acquire=host_acquire
    if a.supervise:
        supervise()
    elif not a.run:
        print(json.dumps(dict(status='PREPARED_NOT_STARTED',jobs=JOBS,
            host='deepx-a100-40g-3',requires_all_8_free=True,wait_data_ready=True,
            background_entry='finite_queue.py --supervise',controller_stall_seconds=1200,
            max_controller_restarts=3,eval_handoff_timeout_seconds=1200),indent=2))
    else:
        try:run()
        except Exception as error:
            active=active_owned_training()
            if not active:
                try:release_drain()
                except Exception as release_error:
                    core.progress('扩大训练释放自身 drain 失败，需检查：'+repr(release_error))
            core.state('RECOVERABLE_CONTROLLER' if active else 'FAILED',error=repr(error),
                       durable_trainers=[r['directory'] for r in active])
            core.progress('扩大训练控制器异常：'+repr(error)+
                ('。durable trainer仍运行，看门狗将收养，不重复开训。' if active else
                 '。本owner drain已释放，原始日志保留，实际失败训练不自动重跑。'))
            raise
