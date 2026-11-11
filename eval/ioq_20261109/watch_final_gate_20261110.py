"""Idempotent CPU-only supervisor for the one-time IOQ final-report decision."""
import datetime
import fcntl
import json
import os
from pathlib import Path
import subprocess
import time

E = Path(__file__).resolve().parents[2]
W = E / 'validation/ioq_20261109/final_20261110'
PY = '/data/yandong.wang/workspace/fore/benchmarks/envs/robotwin-sim/bin/python'


def write(name, value):
    value = dict(value, utc=datetime.datetime.now(datetime.timezone.utc).isoformat())
    p = W / name
    tmp = p.with_suffix('.tmp')
    tmp.write_text(json.dumps(value, indent=2) + '\n')
    tmp.replace(p)


def main():
    W.mkdir(parents=True, exist_ok=True)
    retirement = W / 'RETIREMENT.json'
    if retirement.exists() and json.loads(retirement.read_text()).get('status') == 'RETIRED_BY_USER':
        write('WATCH.json', dict(status='RETIRED_BY_USER', retirement=str(retirement), gpu_started=False))
        return
    with (W / 'supervisor.lock').open('a') as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return
        env = dict(os.environ, CUDA_VISIBLE_DEVICES='', JAX_PLATFORMS='cpu', OMP_NUM_THREADS='4')
        for attempt in range(4):
            log = W / ('gate_' + str(time.time_ns()) + '.log')
            with log.open('x') as stream:
                child = subprocess.Popen([PY, '-B', '-u', str(E / 'eval/ioq_20261109/final_gate_20261110.py'), '--run'],
                    env=env, cwd=E, stdin=subprocess.DEVNULL, stdout=stream,
                    stderr=subprocess.STDOUT, start_new_session=True)
            born = time.time()
            while child.poll() is None:
                write('WATCH.json', dict(status='RUNNING_CPU_GATE', supervisor_pid=os.getpid(),
                    child_pid=child.pid, restart=attempt, log=str(log), gpu_started=False))
                if time.time() - max(born, log.stat().st_mtime) > 1200:
                    child.terminate()
                    try:
                        child.wait(timeout=10)
                    except subprocess.TimeoutExpired:
                        child.kill()
                        child.wait()
                    break
                time.sleep(20)
            write('EXIT_' + str(attempt) + '.json', dict(returncode=child.returncode, log=str(log)))
            if child.returncode == 0:
                write('WATCH.json', dict(status='DECISION_RECORDED', supervisor_pid=os.getpid(), gpu_started=False))
                return
        write('WATCH.json', dict(status='NEEDS_ATTENTION', reason='CPU gate failed after three recovery attempts', gpu_started=False))


if __name__ == '__main__':
    main()
