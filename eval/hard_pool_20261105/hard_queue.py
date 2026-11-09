"""H20 hard pool: a task's three models stay on its first allocated host."""
import argparse
import datetime
import fcntl
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
import time

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT/'eval/gpu_pool_20261104'))
import admission
sys.path.insert(0, str(ROOT/'eval'))
import coverage_drain_20261109 as coverage_drain
from priority import WORK, SHARED

HOST = next((h for h, name in admission.HOSTS.items() if name == socket.gethostname()), 'unknown')
NODE = WORK/'nodes'/HOST
PY = Path('/data/yandong.wang/workspace/shared/envs/openpi-fore-v2/bin/python')


def utc():
    return datetime.datetime.now(datetime.timezone.utc).isoformat()


def read(path):
    return json.loads(path.read_text()) if path.exists() else {}


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name+'.'+str(os.getpid())+'.tmp')
    temp.write_text(json.dumps(value, indent=2)+'\n'); temp.replace(path)


def identity(pid):
    try:
        fields = Path('/proc', str(pid), 'stat').read_text().rsplit(')', 1)[1].split()
        return dict(pid=pid, start_ticks=int(fields[19])) if fields[0] != 'Z' else None
    except OSError:
        return None


def lock(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    handle = path.open('a')
    if path.stat().st_uid == os.getuid(): os.fchmod(handle.fileno(), 0o666)
    try: fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BaseException: handle.close(); raise
    return handle


def free_cards():
    rows = subprocess.check_output(['nvidia-smi', '--query-gpu=index,uuid,memory.used', '--format=csv,noheader,nounits'], text=True)
    apps = subprocess.check_output(['nvidia-smi', '--query-compute-apps=gpu_uuid', '--format=csv,noheader'], text=True)
    busy = set(apps.splitlines())
    return [int(i) for i, u, m in (r.split(',') for r in rows.splitlines()) if u.strip() not in busy and int(m) <= 256]


def train_group_ready(free):
    value = read(SHARED/'training/small_pilots_20261105/runtime_h20/H204_GANG_REQUEST.json')
    try: age = time.time()-datetime.datetime.fromisoformat(value['utc']).timestamp()
    except (KeyError, ValueError): return False
    return bool(len(free) >= 4 and age < 180 and value.get('ready') and value.get('pending_arms'))


def group_available(bound, host):
    return not bound or bound['host'] == host


def refresh(jobs):
    statuses = {}
    for job in jobs:
        base = WORK/'jobs'/job['name']; terminal = read(base/'TERMINAL.json')
        if terminal:
            statuses[job['name']] = terminal
            continue
        for attempt in range(4):
            directory = base/('attempt'+str(attempt)); started = read(directory/'STARTED.json')
            exited = read(directory/'EXIT.json')
            if exited:
                summary = read(Path(job['out'])/'summary.json')
                if exited.get('returncode') == 0 and summary.get('complete'):
                    terminal = dict(status='COMPLETE', utc=utc(), machine=started['host'], out=job['out'], summary=summary)
                    write(base/'TERMINAL.json', terminal); statuses[job['name']] = terminal
                    break
                if attempt == 3:
                    terminal = dict(status='FAILED', utc=utc(), machine=started.get('host'), attempts_preserved=4)
                    write(base/'TERMINAL.json', terminal); statuses[job['name']] = terminal
                    break
                continue
            if started:
                if started['host'] == HOST and identity(started['owner']['pid']) != started['owner']:
                    trainer = read(directory/'TRAINER_PID.json')
                    try:
                        proc = Path('/proc', str(trainer['pid']))
                        alive = proc.joinpath('cmdline').read_bytes().decode().split('\0')[:-1] == trainer['argv']
                    except (OSError, KeyError):
                        alive = False
                    if not alive:
                        write(directory/'EXIT.json', dict(returncode=None, utc=utc(), reason='Lost local durable runner and trainer'))
                        statuses[job['name']] = dict(status='PENDING', attempt=min(attempt+1, 3))
                        break
                statuses[job['name']] = dict(status='RUNNING', machine=started['host'], gpu=started['gpu'],
                    owner=started['owner'], out=job['out'], summary=read(Path(job['out'])/'summary.json'))
                break
            statuses[job['name']] = dict(status='PENDING', attempt=attempt)
            break
    return statuses


def run():
    if HOST not in ('h20-1', 'h20-2', 'h20-3', 'h20-4', 'a100-1', 'a100-2', 'a100-3'): raise RuntimeError('Authorized evaluation node required')
    os.umask(0); NODE.mkdir(parents=True, exist_ok=True)
    with lock(NODE/'queue.lock'):
        while True:
            jobs = read(WORK/'MANIFEST.json')['jobs']
            focus = read(WORK/'DISPATCH_FOCUS.json')
            allowed = set(focus['names']) if focus.get('enabled') else None
            statuses = refresh(jobs)
            remaining = [j for j in jobs if statuses[j['name']]['status'] not in ('COMPLETE', 'FAILED')]
            dispatch_allowed = coverage_drain.allow_new('legacy_hard', HOST)
            selected = [j for j in remaining if dispatch_allowed and (allowed is None or j['name'] in allowed)]
            write(WORK/'READY_PENDING.json', dict(utc=utc(), ready=bool(selected), pending_jobs=len(selected)))
            if not remaining:
                write(NODE/'CURRENT.json', dict(utc=utc(), host=HOST, owner=identity(os.getpid()),
                      phase='COMPLETE_WITH_FAILURES' if any(v['status']=='FAILED' for v in statuses.values()) else 'COMPLETE',
                      jobs=statuses))
                write(WORK/'ALL_TERMINAL.json', dict(utc=utc(), jobs=statuses)); return
            if not dispatch_allowed:
                write(NODE/'CURRENT.json', dict(utc=utc(), host=HOST, owner=identity(os.getpid()),
                    phase='DRAINING_EXISTING_ONLY', jobs=statuses, new_dispatch_paused=True,
                    dispatch_policy=str(coverage_drain.POLICY)))
                time.sleep(20); continue
            if allowed is not None and not selected:
                write(NODE/'CURRENT.json', dict(utc=utc(),host=HOST,owner=identity(os.getpid()),
                      phase='WAIT_FOCUSED_PANEL_REVIEW',jobs=statuses,focus=focus))
                time.sleep(20);continue
            free = free_cards() if admission.decision(host_key=HOST)['allowed'] else []
            if not train_group_ready(free):
                for job in jobs:
                    if allowed is not None and job['name'] not in allowed: continue
                    rec = statuses[job['name']]
                    if not free or rec['status'] != 'PENDING': continue
                    count = int(job.get('gpu_count', 1))
                    if count < 1 or count > 8: raise ValueError('Invalid requested GPU count')
                    if len(free) < count: continue
                    group = WORK/'groups'/job['task']
                    try: group_lock = lock(group/'allocation.lock')
                    except BlockingIOError: continue
                    handles = [group_lock]
                    try:
                        bound = read(group/'HOST.json')
                        if not group_available(bound, HOST): continue
                        try: handles.append(lock(WORK/'jobs'/job['name']/'job.lock'))
                        except BlockingIOError: continue
                        if refresh([job])[job['name']]['status'] != 'PENDING': continue
                        cards = free[:count]
                        gpu = cards[0] if count == 1 else ','.join(map(str,cards))
                        try:
                            for card in cards:
                                handles.append(lock(SHARED/'validation/gpu_pool_20261104/host_gpu_locks'/socket.gethostname()/f'gpu{card}.lock'))
                                if HOST in ('h20-3', 'h20-4', 'a100-3'):
                                    for root in (ROOT/'validation', ROOT/'validation/recovery_20261026'):
                                        handles.append(lock(root/f'gpu{card}.lock'))
                                elif HOST in ('a100-1','a100-2'):
                                    handles.append(lock(ROOT/'validation/a100_pool_20261104/locks'/socket.gethostname()/f'gpu{card}.lock'))
                        except BlockingIOError: free.pop(0); continue
                        if not set(cards).issubset(free_cards()) or not admission.decision(host_key=HOST)['allowed'] or not coverage_drain.allow_new('legacy_hard', HOST): continue
                        if not bound: write(group/'HOST.json', dict(host=HOST, hostname=socket.gethostname(), utc=utc(), all_three_models_same_host=True))
                        attempt = rec['attempt']; directory = WORK/'jobs'/job['name']/('attempt'+str(attempt)); directory.mkdir(parents=True, exist_ok=True)
                        actual = dict(job, machine=HOST, resume_existing_output=attempt > 0, gpu=gpu,
                                      port_base=job['port_base']+attempt*1000)
                        descriptor = directory/'job.json'; write(descriptor, actual)
                        command = [str(PY), '-u', '-B', str(HERE/'launch.py'), '--job', str(descriptor), '--gpus', str(gpu),
                                   '--sims-per-gpu',str(job.get('sims_per_gpu',1))]
                        runner = ['/usr/bin/python3', '-B', str(ROOT/'training/scaleup_20261104/train_runner.py'), '--directory', str(directory), '--', *command]
                        env = dict(os.environ, CRAFT_LOCK_FDS=','.join(str(h.fileno()) for h in handles[1:]))
                        with (directory/'native.log').open('a') as log:
                            child = subprocess.Popen(runner, cwd=ROOT, env=env, stdin=subprocess.DEVNULL, stdout=log,
                                stderr=subprocess.STDOUT, pass_fds=tuple(h.fileno() for h in handles[1:]), start_new_session=True)
                        write(directory/'STARTED.json', dict(host=HOST, gpu=gpu, owner=identity(child.pid), out=job['out'], utc=utc(), command=command))
                        del free[:count]
                    finally:
                        for handle in handles: handle.close()
            write(NODE/'CURRENT.json', dict(utc=utc(), host=HOST, owner=identity(os.getpid()),
                phase='RUNNING_OR_WAITING' if admission.decision(host_key=HOST)['allowed'] else 'WAIT_NIGHT_WINDOW', jobs=refresh(jobs)))
            time.sleep(20)


def supervise():
    os.umask(0); NODE.mkdir(parents=True, exist_ok=True)
    with lock(NODE/'supervisor.lock'):
        for attempt in range(4):
            if (WORK/'ALL_TERMINAL.json').exists(): return
            with (NODE/('controller_'+str(time.time_ns())+'.log')).open('x') as log:
                child = subprocess.Popen(['/usr/bin/python3', '-u', '-B', str(__file__), '--run'], stdin=subprocess.DEVNULL,
                    stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
            born = time.time()
            while child.poll() is None:
                write(NODE/'SUPERVISOR.json', dict(utc=utc(), owner=identity(os.getpid()), child=identity(child.pid), attempt=attempt))
                current = read(NODE/'CURRENT.json')
                heartbeat = datetime.datetime.fromisoformat(current['utc']).timestamp() if current else born
                if time.time()-max(born, heartbeat) > 1200:
                    child.terminate(); child.wait(timeout=30)
                    break
                time.sleep(20)
            if child.returncode == 0: return
        write(NODE/'NEEDS_ATTENTION.json', dict(utc=utc(), reason='CPU retry limit; existing GPU attempts retained'))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(); parser.add_argument('--run', action='store_true'); parser.add_argument('--supervise', action='store_true')
    args = parser.parse_args()
    if args.supervise: supervise()
    elif args.run: run()
