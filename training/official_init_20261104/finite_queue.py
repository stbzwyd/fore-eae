"""One official-pi05 bottleneck arm after the current scale-up campaign.

CPU waiting is explicit. Reuses durable trainer recovery and GPU ownership;
does not modify the already running data, training or evaluation controllers.
"""
import argparse
import fcntl
import importlib.util
import json
from pathlib import Path
import socket
import sys
import time

HERE = Path(__file__).resolve().parent
E = HERE.parents[1]
RUNTIME = HERE/'runtime'
SCALE = E/'training/scaleup_20261104'
SCALE_EVAL = E/'validation/scaleup_20261104'
OWNER = 'official_init_20261104'
NAME = 'officialinit_20261104_bottleneck_s42'
sys.path.insert(0, str(SCALE))
spec = importlib.util.spec_from_file_location('official_prior_queue', SCALE/'finite_queue.py')
prior = importlib.util.module_from_spec(spec)
spec.loader.exec_module(prior)
core = prior.core
prior.HERE = HERE
prior.RUNTIME = RUNTIME
core.HERE = HERE
core.RUNTIME = RUNTIME
JOBS = [('smoke50', ['--stage', 's1', '--smoke-steps', '50']),
        ('s1', ['--stage', 's1']), ('main', ['--stage', 'main'])]
TERMINAL = {'TRAINING_COMPLETE', 'FAILED', 'NEEDS_ATTENTION', 'UPSTREAM_FAILED'}
prior.TERMINAL_PHASES = TERMINAL


def read(path):
    return json.loads(Path(path).read_text()) if Path(path).exists() else {}


def dependencies():
    """A later initialization experiment must not displace today's campaign."""
    train = read(SCALE/'runtime/CURRENT.json')
    evaluation = read(SCALE_EVAL/'runtime/CURRENT.json')
    if train.get('phase') in {'FAILED', 'NEEDS_ATTENTION'}:
        return 'UPSTREAM_FAILED', {'training': train.get('phase')}
    if not (SCALE/'runtime/EVAL_READY.json').exists():
        return 'WAIT_SCALEUP_TRAINING', {'training': train.get('phase')}
    if evaluation.get('phase') not in {'COMPLETE', 'COMPLETE_WITH_ERRORS', 'FAILED'}:
        return 'WAIT_SCALEUP_EVALUATION', {'evaluation': evaluation.get('phase')}
    ready, path = prior.data_ready()
    if not ready:
        return 'WAIT_DATA', {'receipt': path}
    return 'READY', {'evaluation': evaluation.get('phase'), 'data': path}


# data_ready reads its recipe next to HERE; bind it explicitly to the current
# matched pack rather than copying or changing the original manifest.
def data_ready():
    manifest = read(SCALE/'DATA_MANIFEST.json')
    path = Path(manifest['cf_demos'])/'DATA_READY.json'
    receipt = read(path)
    return receipt.get('status') == 'READY' and receipt.get('cf_path') == manifest['cf_demos'], str(path)


prior.data_ready = data_ready


def drain(enabled):
    with (core.POLICY.parent/'queue_revision.lock').open('a') as handle:
        fcntl.flock(handle, fcntl.LOCK_EX)
        policy = read(core.POLICY)
        current = policy.get('training_drain', {})
        if enabled and current.get('enabled') and current.get('owner') != OWNER:
            return False
        if not enabled and current.get('owner') != OWNER:
            return False
        policy['training_drain'] = dict(current, owner=OWNER, enabled=enabled,
            training_started=enabled, updated_utc=core.utc(),
            scope='One authorized official-pi05-initialized bottleneck, s42, 1000+9000 updates')
        core.atomic(core.POLICY, policy)
    return True


def checkpoint_events():
    checkpoint = E/'checkpoints/pi05_aloha_full_base'/NAME/'9000'
    event = RUNTIME/'EVAL_READY.json'
    if ((checkpoint/'_CHECKPOINT_METADATA').exists()
            and (checkpoint/'params/_METADATA').exists() and not event.exists()):
        baseline = E/'checkpoints/pi05_aloha_full_base/scaleup_20261104_bottleneck_s42/9000'
        core.atomic(event, dict(status='EVAL_READY_NOT_YET_SCHEDULED', utc=core.utc(),
            experiment=NAME, checkpoint=str(checkpoint), training_seed=42,
            total_steps=10000, initialized_from='official_pi05_base_jax',
            baseline=str(baseline), comparison='official-init vs B0-init, both bottleneck and same subsequent 10000 updates',
            confound_disclosed='B0 has 30000 prior RoboTwin updates; this is an initialization-route comparison, not equal lifetime compute',
            service=str(SCALE/'serve_scale.py'), service_args=['--interface', 'bottleneck'],
            eval_plan=str(SCALE_EVAL/'EVAL_PLAN.json'),
            same_machine_same_batch_required=True, results_preserved=True))
        core.progress('官方π0.5初始化瓶颈总10000步完成，已发出独立评测请求；初始化路线比较须同机同批复测B0-init瓶颈。')


core.checkpoint_events = checkpoint_events
prior.checkpoint_events = checkpoint_events


def run():
    if socket.gethostname() != 'deepx-a100-40g-3':
        raise RuntimeError('A100-3 only')
    RUNTIME.mkdir(parents=True, exist_ok=True)
    with (RUNTIME/'queue.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if read(RUNTIME/'CURRENT.json').get('phase') in TERMINAL:
            return
        for label, args in JOBS:
            prior.recover(label)
            terminal = RUNTIME/'jobs'/label/'TERMINAL.json'
            if terminal.exists():
                if read(terminal).get('status') != 'COMPLETE':
                    raise RuntimeError('Failed attempt retained: '+str(terminal))
                checkpoint_events()
                continue
            while True:
                phase, detail = dependencies()
                if phase == 'UPSTREAM_FAILED':
                    core.state(phase, **detail)
                    core.progress('官方初始化后续臂等待的扩大训练失败；本臂尚未启动，保留依赖状态。')
                    return
                if phase != 'READY':
                    core.state(phase, **detail)
                    time.sleep(30)
                    continue
                locks = prior.acquire_nightly(list(range(8)))
                if locks is None:
                    window = prior.admission.decision()
                    core.state('WAIT_ALL8_FREE' if window['allowed'] else 'WAIT_NIGHT_WINDOW',
                               job=label, admission=window)
                    time.sleep(30)
                    continue
                if not drain(True):
                    for handle in locks:
                        handle.close()
                    core.state('WAIT_DRAIN_OWNER', job=label)
                    time.sleep(30)
                    continue
                break
            try:
                result = core.run_child(label, args, list(range(8)), locks)
            finally:
                for handle in locks:
                    handle.close()
            if result['status'] != 'COMPLETE':
                raise RuntimeError('Training failed, dependent stages retained: '+label)
            checkpoint_events()
        if not (RUNTIME/'EVAL_READY.json').exists():
            raise RuntimeError('Trainer exited without its final checkpoint')
        drain(False)
        core.state('TRAINING_COMPLETE', experiment=NAME, eval_request=str(RUNTIME/'EVAL_READY.json'))


def main():
    sys.path.insert(0,str(E/'eval/queue_cleanup_20261111'))
    from retirement_policy import guard as retirement_guard
    retirement_guard('official_init')
    parser = argparse.ArgumentParser()
    parser.add_argument('--run', action='store_true')
    parser.add_argument('--supervise', action='store_true')
    args = parser.parse_args()
    if not (args.run or args.supervise):
        phase, detail = dependencies()
        print(json.dumps(dict(status='PLAN_ONLY', next=phase, detail=detail,
            jobs=JOBS, experiment=NAME, new_training_arms=1,
            no_gpu_started=True, wait_for='Current expanded training/evaluation chain to finish'), indent=2))
        return
    if socket.gethostname() != 'deepx-a100-40g-3':
        raise RuntimeError('A100-3 only')
    if args.supervise:
        phase = prior.watchdog_loop(command=['/usr/bin/python3', '-u', '-B', str(__file__), '--run'])
        if phase in {'FAILED', 'NEEDS_ATTENTION', 'UPSTREAM_FAILED'}:
            if not prior.active_owned_training():
                drain(False)
            core.progress('官方初始化后续队列终止，状态 '+phase+'；已有结果和训练日志保留。')
        return
    try:
        run()
    except Exception as exc:
        core.state('FAILED', error=repr(exc))
        if not prior.active_owned_training():
            drain(False)
        core.progress('官方初始化后续训练停止：'+repr(exc))
        raise


if __name__ == '__main__':
    main()
