"""Finite local evaluation; adopt durable attempts and retain technical failures."""
import argparse
import datetime
import fcntl
import json
import os
from pathlib import Path
import subprocess
import sys
import time

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
WORK = HERE/'runtime'
PY = ROOT.parents[3]/'shared/envs/openpi-fore-v2/bin/python'


def read(path):
    return json.loads(path.read_text()) if path.exists() else {}


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name+'.'+str(os.getpid())+'.tmp')
    tmp.write_text(json.dumps(value, indent=2)+'\n'); tmp.replace(path)


def utc():
    return datetime.datetime.now(datetime.timezone.utc).isoformat()


def identity(pid):
    try:
        fields = Path('/proc', str(pid), 'stat').read_text().rsplit(')', 1)[1].split()
        return dict(pid=pid, start_ticks=int(fields[19])) if fields[0] != 'Z' else None
    except OSError:
        return None


def run():
    WORK.mkdir(parents=True, exist_ok=True)
    with (WORK/'controller.lock').open('a') as guard:
        fcntl.flock(guard, fcntl.LOCK_EX | fcntl.LOCK_NB)
        manifest = read(HERE/'MANIFEST.json')
        jobs = manifest['jobs']
        while True:
            state = {}
            for job in jobs:
                base = WORK/'jobs'/job['name']; base.mkdir(parents=True, exist_ok=True)
                terminal = read(base/'TERMINAL.json')
                if terminal:
                    state[job['name']] = terminal
                    continue
                if job.get('requires'):
                    gate = read(WORK/'jobs'/job['requires']/'TERMINAL.json')
                    if gate.get('status') != 'COMPLETE':
                        state[job['name']] = dict(status='WAIT_P_SMOKE')
                        if gate.get('status') == 'FAILED':
                            write(base/'TERMINAL.json', dict(status='FAILED', reason='P smoke failed', utc=utc()))
                        continue
                for attempt in range(3):
                    directory = base/('attempt'+str(attempt))
                    started = read(directory/'STARTED.json')
                    exit_record = read(directory/'EXIT.json')
                    if started and not exit_record:
                        if identity(started['owner']['pid']) == started['owner']:
                            actual = read(Path(started['out'])/'summary.json')
                            state[job['name']] = dict(status='RUNNING', gpu=job['gpu'], attempt=attempt,
                                owner=started['owner'], out=started['out'], summary=actual)
                            break
                        write(directory/'EXIT.json', dict(returncode=None, reason='Durable runner lost; previous output retained', utc=utc()))
                        continue
                    if exit_record:
                        summary = read(Path(started['out'])/'summary.json')
                        if exit_record.get('returncode') == 0 and summary.get('complete'):
                            terminal = dict(status='COMPLETE', utc=utc(), attempt=attempt,
                                            out=started['out'], gpu=job['gpu'], summary=summary)
                            write(base/'TERMINAL.json', terminal); state[job['name']] = terminal
                            break
                        continue
                    directory.mkdir(parents=True, exist_ok=True)
                    actual = dict(job)
                    if attempt:
                        if not actual.get('resume_existing_output'):
                            actual['name'] += '_retry'+str(attempt)
                            actual['out'] = str(ROOT/'eval/results'/actual['name'])
                        actual['port_base'] += attempt*100
                    descriptor = directory/'job.json'; write(descriptor, actual)
                    command = [str(PY), '-u', '-B', str(HERE/'launch.py'), '--job', str(descriptor),
                               '--gpus', str(job['gpu']), '--sims-per-gpu', '1']
                    runner = ['/usr/bin/python3', '-B', str(ROOT/'training/scaleup_20261104/train_runner.py'),
                              '--directory', str(directory), '--', *command]
                    with (directory/'native.log').open('x') as log:
                        child = subprocess.Popen(runner, cwd=ROOT, stdin=subprocess.DEVNULL,
                            stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
                    started = dict(owner=identity(child.pid), utc=utc(), command=command, out=actual['out'])
                    write(directory/'STARTED.json', started)
                    state[job['name']] = dict(status='STARTING', gpu=job['gpu'], attempt=attempt, **started)
                    break
                else:
                    terminal = dict(status='FAILED', utc=utc(), reason='Three technical attempts retained')
                    write(base/'TERMINAL.json', terminal); state[job['name']] = terminal
            value = dict(utc=utc(), host='a100-3', batch=manifest['batch'], owner=identity(os.getpid()), jobs=state)
            write(WORK/'CURRENT.json', value)
            if all(v.get('status') in ('COMPLETE', 'FAILED', 'CANCELLED', 'REUSED_EXISTING') for v in state.values()):
                write(WORK/'ALL_TERMINAL.json', value)
                return
            time.sleep(20)


def supervise():
    WORK.mkdir(parents=True, exist_ok=True)
    with (WORK/'supervisor.lock').open('a') as guard:
        fcntl.flock(guard, fcntl.LOCK_EX | fcntl.LOCK_NB)
        for attempt in range(4):
            if (WORK/'ALL_TERMINAL.json').exists():
                return
            with (WORK/('controller_'+str(time.time_ns())+'.log')).open('x') as log:
                child = subprocess.Popen(['/usr/bin/python3', '-B', str(__file__), '--run'],
                    stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
            born = time.time()
            while child.poll() is None:
                current = read(WORK/'CURRENT.json')
                stamp = datetime.datetime.fromisoformat(current['utc']).timestamp() if current else born
                write(WORK/'SUPERVISOR.json', dict(utc=utc(), owner=identity(os.getpid()), child=identity(child.pid), attempt=attempt))
                if time.time()-max(stamp, born) > 1200:
                    child.terminate(); child.wait(timeout=30)
                    break
                time.sleep(20)
            if child.returncode == 0:
                return
        write(WORK/'NEEDS_ATTENTION.json', dict(utc=utc(), reason='CPU restart budget exhausted'))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--run', action='store_true')
    parser.add_argument('--supervise', action='store_true')
    args = parser.parse_args()
    if args.supervise:
        supervise()
    elif args.run:
        run()
