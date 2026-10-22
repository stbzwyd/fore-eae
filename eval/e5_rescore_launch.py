"""Run e5_rescore.py over finished E5 arms: one checkQ_5k server on --gpu, --workers sim workers on the same GPU.

  JAX python: python e5_rescore_launch.py --gpu 7 --port 60600 --workers 8 results/e5_first_n8 results/e5_score_n8
Output: results/<arm>_rescore/. Waits for each source's summary.json to be complete.
"""
import argparse
import json
from pathlib import Path
import signal
import socket
import subprocess
import time

from eae_launch import HERE, JAX, SIM, clean_environment, sim_environment


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('sources', nargs='+', type=Path)
    parser.add_argument('--gpu', type=int, required=True)
    parser.add_argument('--port', type=int, required=True)
    parser.add_argument('--workers', type=int, default=8)
    args = parser.parse_args()
    sources = [(HERE/s).resolve() for s in args.sources]
    spec = json.loads((sources[0]/'spec.json').read_text())
    env, children = clean_environment(), []
    logs = HERE/'results'/f'{sources[0].name}_rescore'/'logs'; logs.mkdir(parents=True, exist_ok=True)

    def launch(name, command, child_env):
        cache = Path('/tmp/eae_eval_cache/rescore')/name; cache.mkdir(parents=True, exist_ok=True)
        child_env = dict(child_env, TMPDIR=str(cache), NUMBA_CACHE_DIR=str(cache), MPLCONFIGDIR=str(cache))
        with (logs/f'{name}.log').open('a') as log:
            child = subprocess.Popen(command, cwd=HERE, env=child_env, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
        children.append(child); return child

    def stop(*_): raise InterruptedError('stopped')
    signal.signal(signal.SIGTERM, stop)
    try:
        with socket.socket() as sock:
            assert sock.connect_ex(('127.0.0.1', args.port)) != 0, f'port {args.port} occupied'
        ready = logs/'server_ready.json'; ready.unlink(missing_ok=True)
        server = launch('server', [str(JAX), '-B', '-u', str(HERE/'eae_serve.py'), '--checkpoint', spec['checkpoint'], '--variant',
                                   spec['variant'], '--port', str(args.port), '--ready', str(ready)],
                        dict(env, CUDA_VISIBLE_DEVICES=str(args.gpu), JAX_PLATFORMS='cuda', XLA_PYTHON_CLIENT_PREALLOCATE='false'))
        while not ready.exists():
            if server.poll() is not None: raise RuntimeError('server exited')
            time.sleep(5)
        for source in sources:
            while not json.loads((source/'summary.json').read_text())['complete']: time.sleep(60)
            out = source.with_name(f'{source.name}_rescore')
            for attempt in range(5):
                workers = [launch(f'{source.name}_sim{i}', [str(SIM), '-B', '-u', str(HERE/'e5_rescore.py'), '--source', str(source),
                                  '--out', str(out), '--shard', str(i), '--num-shards', str(args.workers), '--port', str(args.port)],
                                  sim_environment(env, args.gpu)) for i in range(args.workers)]
                codes = [w.wait() for w in workers]
                print(json.dumps(dict(source=source.name, attempt=attempt, exit_codes=codes)), flush=True)
                if not any(codes): break
    finally:
        for child in reversed(children):
            if child.poll() is None:
                child.terminate()
                try: child.wait(timeout=15)
                except subprocess.TimeoutExpired: child.kill()


if __name__ == '__main__':
    main()
