"""Registration and per-task worker for CORD + Rel-CF (relation_s42) clean 50 x 100 evaluation."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import signal
import socket
import subprocess
import sys
import time

HERE = Path(__file__).resolve().parent
REL_DIR = HERE.parent
E = REL_DIR.parents[1]
WRIST_DIR = E / 'training/supplement_20261119'
sys.path.insert(0, str(WRIST_DIR))
import whole  # reuses whole.child, whole.R0, whole.eae_launch

BATCH = 'relation-full50-20261130-r0'
ARM = 'relation_s42'
HOSTS = tuple(os.environ.get('CORD_EVAL_HOSTS', '').split(','))
MANIFEST = HERE / 'REGISTRATION.json'
OUT = HERE / 'whole' / ARM
CHECKPOINT = E / 'checkpoints/pi05_aloha_full_base/relation_cf_20261124_s42/3000'
REUSED_TASKS = ['blocks_ranking_rgb', 'pick_diverse_bottles', 'pick_dual_bottles', 'stack_blocks_three']


def load(p):
    return json.loads(Path(p).read_bytes())


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def register():
    finished = load(REL_DIR / 'runs/relation_s42/FINISHED.json')
    if finished.get('status') != 'PASS' or Path(finished['checkpoint']) != CHECKPOINT:
        raise ValueError('Missing completed relation_s42 training receipt')
    if not (CHECKPOINT / 'params/_METADATA').is_file() or CHECKPOINT.name != '3000':
        raise ValueError(f'Missing final relation_s42 checkpoint: {CHECKPOINT}')

    old = load(WRIST_DIR / 'EVAL_CONTRACT.json')
    cfg = old['whole_task']
    source = Path(cfg['source_contract'])
    if sha(source) != cfg['source_contract_sha256']:
        raise ValueError('Original frozen source contract changed')
    contract = load(source)
    if (contract['action_horizon'], contract['execute_steps'], contract['denoise_steps']) != (50, 50, 10):
        raise ValueError('Wrong historical action protocol')

    panels = {}
    for task, p in contract['panels'].items():
        rows = load(p['path'])['accepted']
        if (len(rows) != 100 or sha(p['path']) != p['sha256'] or
                [dict(episode=i, **r) for i, r in enumerate(rows)] != p['scenes']):
            raise ValueError(f'Incompatible panel for {task}')
        panels[task] = dict(panel_path=p['path'], sha256=p['sha256'])

    reused = sorted(REUSED_TASKS)
    remaining = sorted(set(panels) - set(reused))
    if len(panels) != 50 or len(remaining) != 46:
        raise ValueError('Expected 4 reused tasks and 46 remaining tasks')

    for task in reused:
        directory = REL_DIR / 'evaluation/whole' / ARM / task
        descriptor = load(directory / 'REGISTRATION.json')
        if (descriptor['checkpoint'] != str(CHECKPOINT) or descriptor['noise_contract'] != whole.R0 or
                descriptor['replicate'] != 0 or descriptor['episodes'] != list(range(100)) or
                descriptor['historical_contract_sha256'] != cfg['source_contract_sha256']):
            raise ValueError(f'Incompatible reused descriptor for {task}')
        desc_sha = sha(directory / 'REGISTRATION.json')
        n_success = 0
        for row in contract['panels'][task]['scenes']:
            path = directory / 'episodes' / task / f"episode{row['episode']:03d}" / 'result.json'
            done = load(path)
            if not done['complete'] or done['registration_sha256'] != desc_sha or any(
                    done[k] != row[k] for k in ('episode', 'seed', 'language')):
                raise ValueError(f'Incomplete or mismatched reused episode {path}')
            n_success += int(done['success'])
        summary = load(directory / 'SUMMARY.json')
        if summary['episodes'] != 100 or summary['successes'] != n_success or summary['status'] != 'COMPLETE':
            raise ValueError(f'Reused summary mismatch for {task}')

    data = dict(
        batch=BATCH,
        model=ARM,
        checkpoint=str(CHECKPOINT),
        hosts=list(HOSTS),
        source_contract=str(source),
        source_contract_sha256=cfg['source_contract_sha256'],
        train_seed=42,
        noise_contract=whole.R0,
        replicate=0,
        protocol='clean',
        action_horizon=50,
        execute_steps=50,
        denoise_steps=10,
        episodes=list(range(100)),
        panels=panels,
        reused_tasks=reused,
        remaining_tasks=remaining,
        reused_episodes=400,
        new_episodes=4600,
        total_episodes=5000,
        plan='CORD + Rel-CF (relation_s42/3000) full 50x100 benchmark evaluation; reuses 4 completed tasks and evaluates remaining 46 tasks.',
    )
    if MANIFEST.exists():
        if load(MANIFEST) != data:
            raise ValueError('Existing registration differs')
    else:
        whole.eae_launch.atomic(MANIFEST, data)


def panel_lookup(config, arm, task):
    manifest = load(MANIFEST)
    if arm != ARM or task not in manifest['remaining_tasks'] or manifest['source_contract_sha256'] != config['source_contract_sha256']:
        raise ValueError(f'Unregistered relation full50 task {arm}/{task}')
    return manifest['panels'][task]


def evaluate_task(task, gpu, lock_fds):
    if socket.gethostname() not in HOSTS:
        raise RuntimeError(f'Host {socket.gethostname()} not in {HOSTS}')
    manifest = load(MANIFEST)
    panel_lookup({'source_contract_sha256': manifest['source_contract_sha256']}, ARM, task)
    if not (CHECKPOINT / 'params/_METADATA').is_file():
        raise FileNotFoundError(CHECKPOINT)

    root = (OUT / task).resolve()
    pin = root / 'REGISTRATION.json'
    job = dict(
        model=ARM,
        interface='bottleneck',
        checkpoint=str(CHECKPOINT.resolve()),
        step=3000,
        total_optimizer_updates=13000,
        replicate=0,
        host=socket.gethostname(),
        historical_contract=manifest['source_contract'],
        task=task,
        episodes=list(range(100)),
        out=str(root),
        noise_contract=whole.R0,
        stage='all',
        historical_contract_sha256=manifest['source_contract_sha256'],
        comparison_scope=BATCH,
    )
    root.mkdir(exist_ok=True, parents=True)
    if pin.exists() and load(pin) != job:
        raise ValueError(f'Incompatible registration {pin}')
    if not pin.exists():
        whole.eae_launch.atomic(pin, job)

    runtime = root / 'attempts' / str(time.time_ns())
    runtime.mkdir(exist_ok=False, parents=True)
    (runtime / 'logs').mkdir()
    port = 57600 + gpu
    job.update(port=port, runtime=str(runtime), immutable_descriptor_sha256=sha(pin))
    whole.eae_launch.atomic(runtime / 'JOB.json', job)
    norm = CHECKPOINT / 'assets/fore/robotwin2_clean50x50_official_pi05/norm_stats.json'
    whole.eae_launch.atomic(
        runtime / 'official_registration.json',
        dict(checkpoint=job['checkpoint'], norm_stats_sha256=sha(norm), step=3000, descriptor_sha256=sha(pin)),
    )
    whole.eae_launch.atomic(
        runtime / 'official_launcher_ready.json',
        dict(ready=True, source_contract=manifest['source_contract_sha256']),
    )
    env = dict(whole.eae_launch.clean_environment(), FORE_REUSE50_JOB=str(runtime / 'JOB.json'))
    ready = runtime / 'server_ready.json'

    def stop_signal(*_):
        raise InterruptedError('Owned relation_s42 evaluation stopped')

    signal.signal(signal.SIGTERM, stop_signal)
    entrypoint = str(Path(__file__).resolve())
    with (runtime / 'server.log').open('a') as log, (runtime / 'worker.log').open('a') as simlog:
        server = subprocess.Popen(
            [str(whole.eae_launch.JAX), '-Bu', entrypoint, 'serve', '--checkpoint', job['checkpoint'], '--port', str(port), '--ready', str(ready)],
            env=dict(env, CUDA_VISIBLE_DEVICES=str(gpu), JAX_PLATFORMS='cuda', XLA_PYTHON_CLIENT_PREALLOCATE='false'),
            stdout=log, stderr=subprocess.STDOUT, cwd=E, pass_fds=lock_fds,
        )
        sim = None
        try:
            started = time.monotonic()
            while not ready.exists():
                if server.poll() is not None or time.monotonic() - started > 3600:
                    raise RuntimeError(f'Policy failed to start; see {log.name}')
                time.sleep(3)
            sim = subprocess.Popen(
                [str(whole.eae_launch.SIM), '-Bu', entrypoint, 'worker', '--stage', 'all', '--shard', '0', '--port', str(port)],
                env=whole.eae_launch.sim_environment(env, gpu),
                stdout=simlog, stderr=subprocess.STDOUT, cwd=E, pass_fds=lock_fds,
            )
            while sim.poll() is None:
                if server.poll() is not None:
                    raise RuntimeError(f'Policy exited before simulation; see {log.name}')
                time.sleep(3)
            if sim.returncode:
                raise RuntimeError(f'Simulation failure; see {simlog.name}')
        finally:
            for process in (sim, server):
                if process and process.poll() is None:
                    process.terminate()
                    try:
                        process.wait(15)
                    except subprocess.TimeoutExpired:
                        process.kill()
                        process.wait()

    records = [load(root / 'episodes' / task / f'episode{ep:03d}/result.json') for ep in range(100)]
    if any(r['registration_sha256'] != sha(pin) or not r['complete'] for r in records):
        raise ValueError('Incomplete task results')
    whole.eae_launch.atomic(
        root / 'SUMMARY.json',
        dict(status='COMPLETE', successes=sum(r['success'] for r in records), episodes=100, task=task, model=ARM),
    )


if __name__ == '__main__':
    if sys.argv[1] in ('serve', 'worker'):
        whole.child(sys.argv.pop(1), task_lookup=panel_lookup)
    elif sys.argv[1] == 'register':
        register()
        print(MANIFEST)
    else:
        cli = argparse.ArgumentParser()
        cli.add_argument('task')
        cli.add_argument('gpu', type=int)
        args = cli.parse_args()
        fds = tuple(int(i) for i in os.environ['FORE_REL_FULL50_FDS'].split(','))
        evaluate_task(args.task, args.gpu, fds)
