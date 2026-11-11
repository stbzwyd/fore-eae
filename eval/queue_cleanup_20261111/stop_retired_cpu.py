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
scripts = {str(E/rel): rel for rel in ['eval/coverage_20261109/controller.py','eval/selectivity_20261110/controller.py','training/official_init_20261104/finite_queue.py','validation/scaleup_20261104/eval_queue.py']}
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
receipt=dict(status='RETIRED_CPU_QUEUES_STOPPED',utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),host=host,cpu_signalled=sent,gpu_pids_before=gpu_before,gpu_pids_after=m.gpu_pids(),gpu_pids_signalled=[])
out=E/'validation/queue_cleanup_20261111'/('CPU_STOP_'+host+'.json');out.write_text(json.dumps(receipt,indent=2)+'\n');print(json.dumps(receipt))
