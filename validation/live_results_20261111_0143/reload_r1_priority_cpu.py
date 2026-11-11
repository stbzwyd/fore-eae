"""Refresh only owned CPU supervisors after their finite retry budget is used."""
import datetime
import fcntl
import importlib.util
import json
import os
from pathlib import Path
import signal
import socket
import subprocess
import time

E = Path(__file__).resolve().parents[2]
s = importlib.util.spec_from_file_location('owned_cpu', E/'validation/coverage_drain_20261109/reload_cpu_controllers.py')
m = importlib.util.module_from_spec(s)
s.loader.exec_module(m)
scripts = {str(E/f'eval/{area}/controller.py'): area for area in ('closed_loop_20261110','coverage_20261109','ioq_20261109')}
assert socket.gethostname() == 'deepx-a100-40g-2'
stamp = datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%dT%H%M%SZ')
host = 'a100-' + socket.gethostname().rsplit('-',1)[1]
before = []
for folder in Path('/proc').iterdir():
    if not folder.name.isdigit(): continue
    try:
        row = m.identity(int(folder.name))
        if row['uid'] == os.getuid() and any(p in row['argv'] for p in scripts) and any(f in row['argv'] for f in ('--run','--supervise')):
            before.append(row)
    except (OSError,ValueError,IndexError): pass
gpu_before = m.gpu_pids()
sent = []
for row in sorted(before, key=lambda r: '--supervise' not in r['argv']):
    assert row['pid'] not in gpu_before
    try: current = m.identity(row['pid'])
    except OSError: continue
    if current['start_ticks'] != row['start_ticks'] or current['argv'] != row['argv']:
        raise RuntimeError('CPU identity changed before refresh')
    os.kill(row['pid'],signal.SIGTERM)
    sent.append(row)
time.sleep(2)
started = []
import sys
if sys.argv[-1] == '--stop':
    print(json.dumps(dict(status='CPU_STOPPED',host=host,signalled=sent,gpu_pids_before=gpu_before,gpu_pids_after=m.gpu_pids(),gpu_pids_signalled=[])))
    raise SystemExit
for script, area in scripts.items():
    n = E/'validation'/area/'nodes'/host
    n.mkdir(parents=True,exist_ok=True)
    leases=[]
    try:
        for name in ('queue.lock','supervisor.lock'):
            h=(n/name).open('a');fcntl.flock(h,fcntl.LOCK_EX|fcntl.LOCK_NB);leases.append(h)
    except BlockingIOError:
        for h in leases:h.close()
        raise RuntimeError('CPU queue still owned; refuse duplicate supervisor')
    for h in leases:h.close()
    attention=n/'NEEDS_ATTENTION.json'
    if attention.exists(): attention.rename(n/f'NEEDS_ATTENTION_before_{stamp}.json')
    with (n/f'cpu_refresh_{stamp}.log').open('x') as log:
        child=subprocess.Popen(['/usr/bin/python3','-B','-u',script,'--supervise'],cwd=E,
            stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
    started.append(dict(area=area,pid=child.pid))
print(json.dumps(dict(utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),host=host,
    signalled=sent,started=started,gpu_pids_before=gpu_before,gpu_pids_after=m.gpu_pids(),
    gpu_pids_signalled=[],reason='Install new queue policy and refresh finite CPU supervisor attempts; all durable GPU workers retained')))
