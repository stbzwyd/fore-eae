"""Launch one EAE evaluation arm: one policy server per GPU, --sims-per-gpu RoboTwin workers per server.

  python eae_launch.py --name e1_b0_exec25 --checkpoint <ckpt> --variant base --arm fixed --execute 25 \
      --tasks @dev_tasks.txt --episodes 0-19 --gpus 0-7

Results: results/<name>/<task>/episodeNNN/result.json, results/<name>/summary.json. Resumable (finished
episodes are skipped); a changed spec for an existing name is refused.
"""
import argparse
import json
import os
from pathlib import Path
import signal
import socket
import subprocess
import time

HERE = Path(__file__).resolve().parent
FORE = next(p for p in HERE.parents if p.name == 'fore')
OLD = FORE/'v2/runs/20261010_v14_benchmarks/evaluation/20261013_padding20'
SIM = FORE/'benchmarks/envs/robotwin-sim/bin/python'
JAX = FORE.parent/'shared/envs/openpi-fore-v2/bin/python'
PORT = 59300


def atomic(path, value):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name+f'.{os.getpid()}.partial')
    tmp.write_text(json.dumps(value, indent=2)+'\n'); tmp.replace(path)


def int_list(text):
    out = []
    for part in text.split(','):
        lo, _, hi = part.partition('-')
        out += list(range(int(lo), int(hi or lo)+1))
    return out


def clean_environment():
    """Same environment hygiene as the official launcher."""
    env = dict(os.environ, OMP_NUM_THREADS='2', OPENBLAS_NUM_THREADS='1', TOKENIZERS_PARALLELISM='false',
               PYTHONDONTWRITEBYTECODE='1')
    for key in ('LD_LIBRARY_PATH', 'LD_PRELOAD'):
        entries = [s for s in env.get(key, '').split(':') if s and '580.173' not in s and 'gpu-runtime-20261011' not in s]
        if entries: env[key] = ':'.join(entries)
        else: env.pop(key, None)
    return env


def sim_environment(env, gpu):
    """Environment of a RoboTwin sim process (eae_run.py workers, build_panels.py)."""
    return dict(env, CUDA_VISIBLE_DEVICES=str(gpu),
                PYTHONPATH=str(OLD/'runtime')+':'+str(OLD.parents[1]/'recovery/20261011/eval_helpers')
                +':'+str(FORE/'starvla')+':'+str(FORE/'benchmark_smoke/pylibs'),
                CUDA_HOME=str(FORE.parent/'shared/envs/cuda-12.4'),
                VK_ICD_FILENAMES='/usr/share/vulkan/icd.d/nvidia_icd.json',
                IMAGEIO_FFMPEG_EXE=str(SIM.with_name('ffmpeg')), PATH=str(SIM.parent)+':'+env['PATH'])


def summarize(spec):
    out = Path(spec['out']); rows = []
    if spec.get('worker') in ('step_eval.py', 'step_oracle.py'):  # step-level workers
        for task in spec['tasks']:
            for episode in spec['episodes']:
                path = out/task/f'episode{episode:03d}'/'result.json'
                if path.exists(): rows.append(json.loads(path.read_text()))
        conditions = {}
        for r in (r for row in rows for r in row['rollouts']):
            c = conditions.setdefault(r['condition'], dict(rollouts=0, successes=0)); c['rollouts'] += 1; c['successes'] += r['success']
        expected = len(spec['tasks'])*len(spec['episodes'])
        value = dict(name=spec['name'], complete=len(rows) == expected, episodes=len(rows), expected=expected,
                     successes=sum(c['successes'] for c in conditions.values()), conditions=conditions, time=time.time())
        atomic(out/'summary.json', value)
        return value
    for task in spec['tasks']:
        for episode in spec['episodes']:
            path = out/task/f'episode{episode:03d}'/'result.json'
            if path.exists():
                row = json.loads(path.read_text())
                rows.append(dict(task=task, episode=episode, success=row['success'], steps=row['steps'],
                                 calls=len(row['calls']), aborts=row['aborts']))
    tasks = {t: dict(done=sum(r['task'] == t for r in rows), successes=sum(r['success'] for r in rows if r['task'] == t))
             for t in spec['tasks']}
    expected = len(spec['tasks'])*len(spec['episodes'])
    calls = sum(r['calls'] for r in rows)
    value = dict(name=spec['name'], complete=len(rows) == expected, episodes=len(rows), expected=expected,
                 successes=sum(r['success'] for r in rows),
                 success_rate=sum(r['success'] for r in rows)/max(len(rows), 1),
                 calls=calls, aborts=sum(r['aborts'] for r in rows), abort_rate_per_call=sum(r['aborts'] for r in rows)/max(calls, 1),
                 tasks=tasks, time=time.time())
    atomic(out/'summary.json', value)
    return value


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--name', required=True)
    parser.add_argument('--checkpoint', required=True)
    parser.add_argument('--variant', required=True)
    parser.add_argument('--arm', choices=('fixed', 'log', 'monitor', 'random', 'step', 'bon'), required=True)
    parser.add_argument('--execute', type=int, default=50)
    parser.add_argument('--rate', type=float, default=None)
    parser.add_argument('--thresholds', type=Path, default=None)
    parser.add_argument('--tasks', required=True, help='comma list or @file')
    parser.add_argument('--episodes', default='0-19')
    parser.add_argument('--gpus', default='0-7')
    parser.add_argument('--sims-per-gpu', type=int, default=2)
    parser.add_argument('--video', action='store_true')
    parser.add_argument('--mlp', default=None, help='bolt-on MLP baseline checkpoint (server --mlp)')
    parser.add_argument('--port-base', type=int, default=PORT, help='server port = base + gpu; distinct per arm sharing a GPU')
    parser.add_argument('--scene-panel', type=Path, default=None, help='own expert-accepted scenes (build_panels.py) instead of the official ones')
    parser.add_argument('--replicate', type=int, default=0, help='noise replicate: 0 = official noise contract')
    parser.add_argument('--record', action='store_true', help='save every call\'s images/state/actions (rollout.npz)')
    parser.add_argument('--conditions', default=None, help='step arm: comma list of instruction conditions (step_eval.CONDITIONS)')
    parser.add_argument('--budget-min', type=int, default=None, help='step arm: minimum actions per step rollout')
    parser.add_argument('--candidates', type=int, default=None, help='bon/step arm: chunks per call')
    parser.add_argument('--select', choices=('score', 'medoid', 'random', 'first'), default=None, help='bon/step arm: selection rule')
    parser.add_argument('--worker', choices=('step_eval.py', 'step_oracle.py'), default=None, help='step arm worker override')
    parser.add_argument('--max-steps', type=int, default=None, help='oracle: first K steps of each scene (default 3)')
    parser.add_argument('--expert-source', type=Path, default=None, help='step arm: copy paired expert.pkl caches from this result directory')
    parser.add_argument('--max-retries', type=int, default=2, help='relaunches of a failed worker (step_eval.py resumes mid-scene)')
    args = parser.parse_args()
    if not 1 <= args.execute <= 50: parser.error('--execute must be in [1, 50]')
    if args.candidates is not None and args.candidates < 1: parser.error('--candidates must be positive')
    if args.max_steps is not None and args.max_steps < 1: parser.error('--max-steps must be positive')
    if (args.worker or args.max_steps or args.expert_source) and args.arm != 'step':
        parser.error('--worker/--max-steps/--expert-source require --arm step')
    tasks = Path(args.tasks[1:]).read_text().split() if args.tasks.startswith('@') else args.tasks.split(',')
    out = HERE/'results'/args.name
    spec = dict(name=args.name, checkpoint=str(Path(args.checkpoint).resolve()), variant=args.variant, arm=args.arm,
                execute=args.execute, rate=args.rate, video=args.video, tasks=tasks, episodes=int_list(args.episodes),
                thresholds=json.loads(args.thresholds.read_text()) if args.thresholds else None, out=str(out),
                mlp=str(Path(args.mlp).resolve()) if args.mlp else None)
    # only non-default, so specs of earlier arms still match on resume
    if args.scene_panel: spec['scene_panel'] = str(args.scene_panel.resolve())
    if args.replicate: spec['replicate'] = args.replicate
    if args.record: spec['record'] = True
    if args.arm == 'step':  # step-level instruction following (step_eval.py)
        spec['worker'] = 'step_eval.py'
        if args.worker: spec['worker'] = args.worker
        if args.conditions: spec['conditions'] = args.conditions.split(',')
        if args.budget_min: spec['budget_min'] = args.budget_min
        if args.expert_source: spec['expert_source'] = str(args.expert_source.resolve())
        if args.max_steps: spec['max_steps'] = args.max_steps
        if args.candidates is not None or args.select is not None:
            if args.candidates is None or args.select not in ('score', 'random', 'first'):
                parser.error('step candidates need --candidates and --select score/random/first')
            spec.update(candidates=args.candidates, select=args.select)
        if spec['worker'] == 'step_oracle.py':
            if not args.candidates: parser.error('oracle needs --candidates and --select')
            if args.conditions and not set(spec['conditions']) <= {'arm', 'object'}:
                parser.error('oracle conditions must be arm,object')
    if args.arm == 'bon':
        assert args.candidates and args.select, 'bon needs --candidates and --select'
        spec.update(candidates=args.candidates, select=args.select)
    assert args.arm != 'monitor' or spec['thresholds'], 'monitor needs --thresholds'
    assert args.arm != 'random' or args.rate is not None, 'random needs --rate'
    if (out/'spec.json').exists():
        old = json.loads((out/'spec.json').read_text())
        assert dict(old, mlp=old.get('mlp')) == spec, f'spec changed for existing {out}'
    atomic(out/'spec.json', spec)
    if args.expert_source:
        from step_artifacts import copy_experts
        copy_experts(args.expert_source, out, tasks, spec['episodes'])
    (out/'logs').mkdir(parents=True, exist_ok=True)
    if summarize(spec)['complete']:
        print(json.dumps(summarize(spec))); return
    env = clean_environment(); gpus = int_list(args.gpus)
    children, servers, workers, retries = [], {}, {}, {}

    def stop(*_): raise InterruptedError('stopped')
    signal.signal(signal.SIGTERM, stop); signal.signal(signal.SIGINT, stop)

    def launch(name, command, child_env):
        # local disk: XLA/ptxas temp files on NFS can be read back half-written
        cache = Path('/tmp/eae_eval_cache')/args.name/name; cache.mkdir(parents=True, exist_ok=True)
        child_env = dict(child_env, TMPDIR=str(cache), NUMBA_CACHE_DIR=str(cache), MPLCONFIGDIR=str(cache))
        with (out/'logs'/f'{name}.log').open('a') as log:
            child = subprocess.Popen(command, cwd=HERE, env=child_env, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
        children.append(child); return child

    shards = len(gpus)*args.sims_per_gpu

    def launch_worker(shard):
        gpu = gpus[shard // args.sims_per_gpu]
        sim_env = sim_environment(env, gpu)
        return launch(f'sim{shard}', [str(SIM), '-B', '-u', str(HERE/spec.get('worker', 'eae_run.py')), '--spec', str(out/'spec.json'),
                                      '--shard', str(shard), '--num-shards', str(shards), '--port', str(args.port_base+gpu)], sim_env)

    try:
        ready = {}
        for gpu in gpus:
            with socket.socket() as sock:
                assert sock.connect_ex(('127.0.0.1', args.port_base+gpu)) != 0, f'port {args.port_base+gpu} occupied'
            ready[gpu] = out/f'server{gpu}_ready.json'; ready[gpu].unlink(missing_ok=True)
            server_env = dict(env, CUDA_VISIBLE_DEVICES=str(gpu), JAX_PLATFORMS='cuda', XLA_PYTHON_CLIENT_PREALLOCATE='false')
            servers[gpu] = launch(f'server{gpu}', [str(JAX), '-B', '-u', str(HERE/'eae_serve.py'), '--checkpoint',
                                                   spec['checkpoint'], '--variant', args.variant, '--port', str(args.port_base+gpu),
                                                   '--ready', str(ready[gpu])] + (['--mlp', spec['mlp']] if spec['mlp'] else []),
                                    server_env)
        started, last, failed = time.monotonic(), 0, {}
        while True:
            for gpu, server in servers.items():
                if server.poll() is not None:
                    raise RuntimeError(f'server GPU{gpu} exited {server.returncode}')
                if ready[gpu].exists():
                    for shard in range(shards):
                        if gpus[shard // args.sims_per_gpu] == gpu and shard not in workers:
                            retries[shard] = 0; workers[shard] = launch_worker(shard)
                elif time.monotonic()-started > 3600:
                    raise TimeoutError(f'GPU{gpu} server load exceeded one hour')
            for shard, worker in list(workers.items()):
                if worker.poll() not in (None, 0) and shard not in failed:
                    if retries[shard] < args.max_retries:
                        retries[shard] += 1; workers[shard] = launch_worker(shard)
                    else:
                        failed[shard] = worker.returncode
            if time.monotonic()-last > 30:
                current = summarize(spec); last = time.monotonic()
                atomic(out/'status.json', dict(episodes=current['episodes'], expected=current['expected'],
                                               successes=current['successes'], retries=retries, failed=failed, time=time.time()))
            if len(workers) == shards and all(w.poll() is not None for w in workers.values()):
                break
            time.sleep(5)
        final = summarize(spec)
        atomic(out/'status.json', dict(phase='complete' if final['complete'] else 'incomplete', failed=failed, **final))
        print(json.dumps({k: v for k, v in final.items() if k != 'tasks'}))
    finally:
        for child in reversed(children):
            if child.poll() is None:
                try: os.killpg(child.pid, signal.SIGTERM)
                except ProcessLookupError: pass
        for child in reversed(children):
            try: child.wait(timeout=15)
            except subprocess.TimeoutExpired:
                os.killpg(child.pid, signal.SIGKILL); child.wait()


if __name__ == '__main__':
    main()
