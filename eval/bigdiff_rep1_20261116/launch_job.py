"""One task/phase using the unchanged native execute50 runtime."""
import argparse
import importlib.util
import os
import signal
import socket
import subprocess
import sys
import time
from pathlib import Path
from protocol import E, H, W, atomic, read, sha, summarize

sys.path.insert(0, str(E / 'eval'))
import eae_launch
sys.path.insert(0, str(E / 'eval/coverage_20261109'))
import dispatch_policy_20261110 as dispatch_policy


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--job', type=Path, required=True)
    parser.add_argument('--gpu', type=int, required=True)
    parser.add_argument('--plan', action='store_true')
    args = parser.parse_args()
    descriptor = read(args.job)
    if args.plan:
        print(__import__('json').dumps(dict(server=str(H / 'serve.py'), worker=str(H / 'worker.py'),
            execute_steps=50, denoise_steps=10, episodes=descriptor['episodes'], stage=descriptor['stage'],
            checkpoint=descriptor['checkpoint'], task=descriptor['task'], gpu_started=False)))
        return
    hostname = socket.gethostname()
    host = 'a100-' + hostname.rsplit('-', 1)[1]
    registered_host = descriptor['assigned_host']
    recovery = read(W / 'RECOVERY_ROUTE.json').get('jobs', {}).get(descriptor['name'])
    if recovery:
        descriptor['assigned_host'] = recovery['assigned_host']
    descriptor['group'] = 'BIGDIFF_REPEAT'
    target_host = dispatch_policy.target_host(descriptor)
    assert hostname.startswith('deepx-a100-') and host == target_host
    assert read(W/'DISPATCH_RELEASE.json').get('release') and read(W/'CPU_CHECK.json').get('status')=='PASS'
    assert dispatch_policy.allow_new(descriptor, host), 'Global whitelist/priority gate'
    fds = tuple(int(x) for x in os.environ.get('CRAFT_LOCK_FDS', '').split(',') if x)
    assert fds, 'Durable idle GPU lease required'
    runtime = args.job.parent / 'official_runtime'
    runtime.mkdir(exist_ok=True)
    (runtime / 'logs').mkdir(exist_ok=True)
    original = W / 'descriptors' / (descriptor['name'] + '.json')
    descriptor.update(runtime=str(runtime), port=descriptor['port_base'] + args.gpu, host=hostname,
                      immutable_descriptor_sha256=sha(original),
                      runtime_assigned_host=target_host, original_assigned_host=registered_host,
                      selection_sha256=sha(W / 'SELECTION.json'))
    runtime_job = runtime / 'JOB.json'
    atomic(runtime_job, descriptor)
    norm = Path(descriptor['checkpoint']) / 'assets/fore/robotwin2_clean50x50_official_pi05/norm_stats.json'
    atomic(runtime / 'official_registration.json', dict(checkpoint=descriptor['checkpoint'], step=descriptor['step'],
        norm_stats_sha256=sha(norm), descriptor_sha256=descriptor['immutable_descriptor_sha256']))
    atomic(runtime / 'official_launcher_ready.json', dict(ready=True, protocol='historical50_native_execute50',
        source_contract=descriptor['historical_contract_sha256']))
    env = dict(eae_launch.clean_environment(), FORE_REUSE50_JOB=str(runtime_job))
    server_env = dict(env, CUDA_VISIBLE_DEVICES=str(args.gpu), JAX_PLATFORMS='cuda', XLA_PYTHON_CLIENT_PREALLOCATE='false')
    sim_env = eae_launch.sim_environment(env, args.gpu)
    ready = runtime / 'server_ready.json'
    children, logs = [], []

    def launch(name, command, child_env):
        log = (runtime / 'logs' / (name + '.log')).open('a')
        logs.append(log)
        child = subprocess.Popen(command, env=child_env, cwd=E, stdin=subprocess.DEVNULL,
            stdout=log, stderr=subprocess.STDOUT, pass_fds=fds)
        children.append(child)
        return child

    def stop(*_):
        raise InterruptedError('Owned historical x100 launcher stopped')

    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGINT, stop)
    try:
        server = launch('policy', [str(eae_launch.JAX), '-B', '-u', str(H / 'serve.py'),
            '--checkpoint', descriptor['checkpoint'], '--port', str(descriptor['port']), '--ready', str(ready)], server_env)
        born = time.monotonic()
        while not ready.exists():
            if server.poll() is not None:
                raise RuntimeError('Policy failed: ' + (runtime / 'logs/policy.log').read_text(errors='replace')[-4000:])
            if time.monotonic() - born > 3600:
                raise TimeoutError('Policy load exceeded one hour')
            time.sleep(5)
        worker = launch('worker', [str(eae_launch.SIM), '-B', '-u', str(H / 'worker.py'),
            '--stage', 'all', '--shard', '0', '--port', str(descriptor['port'])], sim_env)
        while worker.poll() is None:
            summarize(descriptor)
            if server.poll() is not None:
                raise RuntimeError('Policy server exited during evaluation')
            time.sleep(20)
        if worker.returncode:
            raise RuntimeError('Native worker failed: ' + (runtime / 'logs/worker.log').read_text(errors='replace')[-4000:])
        assert summarize(descriptor)['complete'], 'Worker exited before phase complete'
    finally:
        for child in reversed(children):
            if child.poll() is None:
                child.terminate()
                try:
                    child.wait(timeout=15)
                except subprocess.TimeoutExpired:
                    child.kill()
                    child.wait()
        for log in logs:
            log.close()


if __name__ == '__main__':
    main()
