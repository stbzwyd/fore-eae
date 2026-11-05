"""Reload only the exact A100 CPU evaluator; preserve native GPU runners."""
import fcntl
import importlib.util
import json
import os
from pathlib import Path
import signal
import subprocess
import time

E = Path('/data/yandong.wang/workspace/fore/v2/runs/20261020_eae')
A = E/'eval/a100_eval_20261030'
D = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location('cfg_reload_native', A/'controller_r4.py')
c = importlib.util.module_from_spec(spec)
spec.loader.exec_module(c)


def controllers():
    rows = []
    for path in Path('/proc').glob('[0-9]*'):
        who = c.ident(int(path.name))
        if who and who['uid'] == os.getuid() and who['state'] != 'Z':
            if str(A/'controller_r4.py') in who['argv'] and '--run' in who['argv']:
                rows.append(who)
    return rows


def main():
    before = c.read(A/'runtime/state.json')
    workers = {n: v['runner'] for n, v in before['jobs'].items()
               if v.get('status') == 'RUNNING' and v.get('runner')}
    result = dict(utc=c.now(), gpu_workers_signalled=False, workers_before=workers)
    with (A/'runtime/cfg_controller_reload.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        old = controllers()
        if len(old) != 1:
            raise RuntimeError('Expected exactly one existing CPU controller')
        result['old_cpu_controller'] = old[0]
        c.atomic(D/'CFG_RELOAD_STARTED.json', result)
        if not c.same(old[0]):
            raise RuntimeError('CPU controller identity changed')
        fd = os.pidfd_open(old[0]['pid'])
        try:
            signal.pidfd_send_signal(fd, signal.SIGTERM)
        finally:
            os.close(fd)
        deadline = time.monotonic()+45
        while c.same(old[0]) and time.monotonic() < deadline:
            time.sleep(.2)
        if c.same(old[0]):
            result['status'] = 'WAIT_OLD_CPU_EXIT_NO_DUPLICATE_START'
            c.atomic(D/'CFG_RELOAD.json', result)
            raise RuntimeError(result['status'])
        # If a pre-existing keeper restored it, adopt that process.
        live = controllers()
        if live:
            result['new_cpu_controller'] = live[0]
            result['spawned_by'] = 'existing keeper'
        else:
            log = D/f'controller_reload_{time.time_ns()}.log'
            with log.open('x') as out:
                child = subprocess.Popen(['/usr/bin/python3','-u','-B',str(A/'controller_r4.py'),'--run'],
                    cwd=E, stdin=subprocess.DEVNULL, stdout=out, stderr=subprocess.STDOUT,
                    start_new_session=True)
            result['new_cpu_controller'] = c.ident(child.pid)
            result['spawned_by'] = 'single-controller reload'
            result['log'] = str(log)
    time.sleep(3)
    result['workers_same_identity'] = {n: c.same(v) for n,v in workers.items()}
    result['new_cpu_alive'] = c.same(result['new_cpu_controller'])
    result['policy'] = c.scheduler_policy()
    result['status'] = 'RELOADED' if result['new_cpu_alive'] else 'NEW_CPU_FAILED'
    c.atomic(D/'CFG_RELOAD.json',result)
    print(json.dumps(result))


if __name__ == '__main__':
    main()
