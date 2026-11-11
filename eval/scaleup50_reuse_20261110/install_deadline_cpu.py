"""Install local CPU cutoff watcher; optional safe hist50 controller reload."""
import argparse
import hashlib
import os
from pathlib import Path
import signal
import socket
import subprocess
import time

import deadline as d


def matching(script, flags):
    rows=[]
    for p in Path('/proc').iterdir():
        if not p.name.isdigit():continue
        try:
            row=d.identity(int(p.name))
            if row['uid']==os.getuid() and str(script) in row['argv'] and any(f in row['argv'] for f in flags):rows.append(row)
        except (OSError,ValueError,IndexError):pass
    return rows


def gpu_pids():
    raw=subprocess.check_output(['nvidia-smi','--query-compute-apps=pid','--format=csv,noheader,nounits'],text=True,timeout=20)
    return sorted({int(x) for x in raw.splitlines() if x.strip().isdigit()})


def start(script,flag,log):
    with log.open('a') as f:
        return subprocess.Popen(['/usr/bin/python3','-B','-u',str(script),flag],cwd=d.E,
            stdin=subprocess.DEVNULL,stdout=f,stderr=subprocess.STDOUT,start_new_session=True).pid


def main():
    p=argparse.ArgumentParser();p.add_argument('--reload-controller',action='store_true');a=p.parse_args()
    host='a100-'+socket.gethostname().rsplit('-',1)[1];assert host in ('a100-1','a100-2','a100-3')
    out=d.W/'deadline_20261111/nodes'/host;out.mkdir(parents=True,exist_ok=True)
    accepted=d.read(d.W/'deadline_20261111/CPU_ACCEPTANCE.json');assert accepted['status']=='PASS'
    for source in [d.H/'deadline.py',d.H/'controller.py',d.H/'launch_job.py']:
        assert hashlib.sha256(source.read_bytes()).hexdigest()==accepted['source_sha256'][source.name]
    before=gpu_pids();sent=[];watcher=d.H/'deadline.py';controller=d.H/'controller.py'
    existing=matching(watcher,['--watch'])
    watcher_pid=existing[0]['pid'] if existing else start(watcher,'--watch',out/'watch.log')
    if a.reload_controller:
        assert host!='a100-1','A100-1 admission pause is owned by the core160 priority coordinator'
        for row in sorted(matching(controller,['--run','--supervise']),key=lambda x:'--supervise' not in x['argv']):
            assert row['pid'] not in before
            if d.signal_exact(row,signal.SIGTERM):sent.append(row)
        time.sleep(2)
        assert not matching(controller,['--run','--supervise']), 'Old CPU controller still alive'
        start(controller,'--supervise',out/'controller_reload.log')
    time.sleep(1)
    result=dict(utc=d.utc(),host=host,watcher_pid=watcher_pid,watcher=d.read(out/'CURRENT.json'),
        controller=matching(controller,['--run','--supervise']),cpu_signalled=sent,
        gpu_pids_before=before,gpu_pids_after=gpu_pids(),gpu_pids_signalled=[],
        a1001_remains_paused=host=='a100-1',deadline_utc=d.DEADLINE_UTC,
        source_sha256=accepted['source_sha256'])
    d.atomic(out/'INSTALL.json',result);print(__import__('json').dumps(result))


if __name__=='__main__':main()
