"""Runner for the beside discrimination test (Claude, 2026-11-26).

Usage (on the A100 box, from the run directory):
    python3 run.py list
    python3 run.py run relation_s42 --gpu 0 --episodes 0
    python3 run.py run relation_s42 --gpu 0
    python3 run.py status

One cell = one model x stack_blocks_three x the episode list. A policy server is
started on the requested GPU and the simulation worker runs against it.
"""
import argparse
import fcntl
import hashlib
import json
import os
import signal
import socket
import subprocess
import sys
import time
from contextlib import ExitStack
from pathlib import Path

HERE = Path(__file__).resolve().parent
E = HERE.parents[1]
SEM = E / 'eval/semantic_step_gate_20261118'
STEP = E / 'eval/stepcmd_closedloop_20261117'
CK = E / 'checkpoints/pi05_aloha_full_base'
OUT = HERE / 'runs'
TASK = 'stack_blocks_three'
R0 = 'numpy_seedsequence_42_scene_episode_call_v1'
MODELS = {
    'relation_s42': CK / 'relation_cf_20261124_s42/3000',
    'ctrl_s42': CK / 'wrist_supplement_20261119_ctrl_s42/3000',
    'expanded_bn': CK / 'scaleup_20261104_bottleneck_s42/9000',
}
HISTORICAL = E / 'validation/scaleup50_x100_20261112'


def read(path):
    return json.loads(Path(path).read_text())


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(f'{path.name}.{os.getpid()}.tmp')
    temp.write_text(json.dumps(data, indent=2, allow_nan=False) + '\n')
    temp.replace(path)


def pin(path, data):
    path = Path(path)
    if path.exists():
        if read(path) != data:
            raise ValueError(f'Changed registration: {path}')
    else:
        write(path, data)


def outdir(model, tag=''):
    base = OUT / model if not tag else OUT / f'{model}__{tag}'
    return base / TASK


def episodes_done(model, tag=''):
    root = outdir(model, tag) / 'episodes' / TASK
    if not root.is_dir():
        return set()
    done = set()
    for p in root.glob('episode*/result.json'):
        if read(p).get('complete'):
            done.add(int(p.parent.name[7:]))
    return done


def child(role):
    job = read(os.environ['BESIDE_JOB'])
    if role == 'serve':
        sys.path.insert(0, str(STEP))
        import common50
        historical = common50.panel

        def panel():
            base = historical()
            return dict(base, models={**base['models'], job['model']: dict(
                checkpoint=job['checkpoint'], interface='bottleneck')})
        common50.panel = panel
        import serve
        return serve.main()
    sys.path.insert(0, str(HERE))
    sys.path.insert(0, str(SEM))
    import suite
    suite.PANEL = dict(suite.PANEL, models={**suite.PANEL['models'], job['model']: dict(
        checkpoint=job['checkpoint'], interface='bottleneck')})
    import worker_beside
    return worker_beside.main()


def run(model, gpu, episodes, tag=''):
    if not (MODELS[model] / 'params/_METADATA').is_file():
        raise FileNotFoundError(MODELS[model])
    sys.path.insert(0, str(E / 'eval/gpu_pool_20261104'))
    import common
    sys.path.insert(0, str(E / 'eval'))
    import eae_launch as launcher
    root = outdir(model, tag)
    root.mkdir(parents=True, exist_ok=True)
    with ExitStack() as stack:
        cell_lock = stack.enter_context((root / 'cell.lock').open('a'))
        fcntl.flock(cell_lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        inherited = os.environ.get('SCALE_EVAL_LOCK_FDS', '')
        fds = tuple(int(s) for s in inherited.split(',') if s)
        if not fds:
            lock = common.root() / 'host_gpu_locks' / socket.gethostname() / f'gpu{gpu}.lock'
            lock.parent.mkdir(parents=True, exist_ok=True)
            handle = stack.enter_context(lock.open('a'))
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
            fds = (handle.fileno(),)
        for fd in fds:
            os.fstat(fd)
        if gpu not in common.gpu_snapshot()['idle_gpu_indices']:
            raise BlockingIOError(f'GPU {gpu} is occupied')
        reg = dict(model=model, interface='bottleneck', checkpoint=str(MODELS[model]), step=3000, shard=tag or 'main',
                   total_optimizer_updates=13000, task=TASK, episodes=episodes, out=str(root),
                   noise_contract=R0, replicate=0, condition='beside',
                   comparison_scope='beside command after relation counterfactual training')
        pin(root / 'REGISTRATION.json', reg)
        port = 57820 + gpu
        job = dict(reg, port=port, gpu=gpu, host=socket.gethostname(), runtime=str(root))
        write(root / 'JOB.json', job)
        policy = root / 'POLICY.json'
        write(policy, dict(job, condition='taskcmd'))
        norm = MODELS[model] / 'assets/fore/robotwin2_clean50x50_official_pi05/norm_stats.json'
        pin(root / 'official_registration.json', dict(
            checkpoint=str(MODELS[model]), norm_stats_sha256=sha(norm), step=3000,
            descriptor_sha256=sha(root / 'JOB.json')))
        pin(root / 'official_launcher_ready.json', dict(ready=True, source_contract='beside_20261126'))
        env = dict(launcher.clean_environment(), FORE_REUSE50_JOB=str(policy), BESIDE_JOB=str(root / 'JOB.json'))
        ready = root / f'server_ready_{time.time_ns()}.json'
        prog = str(Path(__file__).resolve())
        stamp = time.time_ns()

        def interrupted(*_):
            raise InterruptedError('Evaluation interrupted')
        signal.signal(signal.SIGTERM, interrupted)
        with (root / f'policy.{stamp}.log').open('w') as log, (root / f'worker.{stamp}.log').open('w') as simlog:
            server = subprocess.Popen([str(launcher.JAX), '-Bu', prog, 'child', 'serve',
                                       '--checkpoint', str(MODELS[model]), '--port', str(port),
                                       '--ready', str(ready)], cwd=E, pass_fds=fds,
                                      env=dict(env, CUDA_VISIBLE_DEVICES=str(gpu), JAX_PLATFORMS='cuda',
                                               XLA_PYTHON_CLIENT_PREALLOCATE='false'),
                                      stdout=log, stderr=subprocess.STDOUT)
            sim = None
            try:
                deadline = time.monotonic() + 3600
                while not ready.is_file():
                    if server.poll() is not None or time.monotonic() >= deadline:
                        raise RuntimeError(f'Policy initialization failed: {log.name}')
                    time.sleep(3)
                sim = subprocess.Popen([str(launcher.SIM), '-Bu', prog, 'child', 'worker'],
                                       cwd=E, pass_fds=fds, env=launcher.sim_environment(env, gpu),
                                       stdout=simlog, stderr=subprocess.STDOUT)
                while sim.poll() is None:
                    if server.poll() is not None:
                        raise RuntimeError(f'Policy server exited: {log.name}')
                    time.sleep(3)
                if sim.returncode:
                    raise RuntimeError(f'Simulation failed: {simlog.name}')
            finally:
                for process in (sim, server):
                    if process and process.poll() is None:
                        process.terminate()
                        try:
                            process.wait(20)
                        except subprocess.TimeoutExpired:
                            process.kill()
                            process.wait()


def report():
    rows = {}
    for model in MODELS:
        found = {}
        for p in sorted(OUT.glob(f'{model}*/episodes/{TASK}/episode*/result.json')):
            r = read(p)
            found.setdefault(r['episode'], r)
        labels = {}
        for ep, r in found.items():
            labels.setdefault(r['verdict']['label'], []).append(ep)
        per_ep = {str(ep): r['verdict']['label'] for ep, r in sorted(found.items())}
        rows[model] = dict(done=len(found), labels={k: len(v) for k, v in labels.items()},
                           per_episode=per_ep)
    return rows


def main():
    if sys.argv[1:2] == ['child']:
        role = sys.argv[2]
        del sys.argv[1:3]
        return child(role)
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest='cmd', required=True)
    sub.add_parser('list')
    sub.add_parser('status')
    sub.add_parser('report')
    r = sub.add_parser('run')
    r.add_argument('model', choices=list(MODELS))
    r.add_argument('--gpu', type=int, required=True)
    r.add_argument('--episodes', default='all')
    r.add_argument('--tag', default='')
    args = parser.parse_args()
    if args.cmd == 'list':
        data = {m: dict(checkpoint=str(c), done=sorted(episodes_done(m)),
                        shards=sorted(p.name for p in OUT.glob(f'{m}*'))) for m, c in MODELS.items()}
    elif args.cmd == 'run':
        eps = list(range(50)) if args.episodes == 'all' else [
            int(x) for x in args.episodes.split(',')]
        data = run(args.model, args.gpu, eps, args.tag)
    elif args.cmd == 'status':
        data = {m: len(episodes_done(m)) for m in MODELS}
    else:
        data = report()
    print(json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False))


if __name__ == '__main__':
    main()
