"""Reload only named, owned CPU controllers; preserve all GPU workers."""
import fcntl
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

import admission
import common as c
import host_control


def main():
    key = c.host_key()
    specs = {}
    starts = []
    if key.startswith('h20-'):
        specs[c.HERE/'h20_dispatch.py'] = {'--supervise', '--component'}
    elif key in {'a100-1', 'a100-2'}:
        specs[c.HERE/'a100_node.py'] = {'--supervise', '--run'}
        if key == 'a100-2':
            p = c.E/'training/scaleup_20261104/recover_data_20261105.py'
            specs[p] = {'--supervise', '--run'}
            starts.append([str(p), '--supervise'])
    else:
        for p in [c.HERE/'fleet.py', c.E/'training/scaleup_20261104/finite_queue.py',
                  c.E/'training/official_init_20261104/finite_queue.py',
                  c.E/'validation/scaleup_20261104/eval_queue.py']:
            specs[p] = {'--supervise', '--run'}
            starts.append([str(p), '--supervise'])
        old = c.E/'eval/a100_eval_20261030/controller_r4.py'
        keeper = c.E/'eval/four_tweaks_20261031/followup_watchdog_r3.py'
        specs[old] = {'--run'}
        specs[keeper] = set()
        starts.extend([[str(old), '--run'], [str(keeper)]])
    runtime = c.runtime()
    runtime.mkdir(parents=True, exist_ok=True)
    before = c.gpu_snapshot()
    stopped = []
    with (runtime/'ensure.lock').open('a') as mutex:
        fcntl.flock(mutex, fcntl.LOCK_EX)
        candidates = []
        for proc in Path('/proc').glob('[0-9]*'):
            try:
                pid = int(proc.name)
                if pid == os.getpid() or proc.stat().st_uid != os.getuid(): continue
                argv = [s.decode() for s in (proc/'cmdline').read_bytes().split(b'\0') if s]
                for script, flags in specs.items():
                    if str(script) in argv and (not flags or flags.intersection(argv)):
                        owner = c.identity(pid)
                        if c.alive(owner):
                            candidates.append(dict(owner=owner, argv=argv, script=str(script)))
                        break
            except (OSError, ValueError):
                continue
        candidates.sort(key=lambda v: ('--supervise' not in v['argv'] and
                                      not v['script'].endswith('followup_watchdog_r3.py'), v['owner']['pid']))
        for row in candidates:
            if c.alive(row['owner']):
                current = [s.decode() for s in Path('/proc', str(row['owner']['pid']), 'cmdline').read_bytes().split(b'\0') if s]
                if current != row['argv']: raise RuntimeError('CPU command identity changed')
                os.kill(row['owner']['pid'], signal.SIGTERM)
                stopped.append(row)
        for _ in range(50):
            if all(not c.alive(row['owner']) for row in stopped): break
            time.sleep(.1)
        if any(c.alive(row['owner']) for row in stopped):
            raise RuntimeError('CPU controller did not exit; no GPU process was signalled')
    ensured = host_control.ensure() if key != 'a100-3' else {}
    spawned = []
    for args in starts:
        log = runtime/f'night_reload_{Path(args[0]).stem}_{time.time_ns()}.log'
        argv = ['/usr/bin/python3', '-u', '-B', *args]
        with log.open('x') as stream:
            child = subprocess.Popen(argv, cwd=c.E, stdin=subprocess.DEVNULL,
                                     stdout=stream, stderr=subprocess.STDOUT, start_new_session=True)
        spawned.append(dict(owner=c.identity(child.pid), command=argv, log=str(log)))
    time.sleep(2)
    result = dict(utc=c.utc(), host_key=key, admission=admission.decision(),
                  stopped_cpu_only=stopped, ensured=ensured, spawned=spawned,
                  gpu_before=before, gpu_after=c.gpu_snapshot(),
                  current=c.read(runtime/'CURRENT.json'), gpu_workers_signalled=False)
    c.atomic(runtime/f'NIGHT_RELOAD_{time.time_ns()}.json', result)
    print(json.dumps(result, ensure_ascii=False))


if __name__ == '__main__':
    main()
