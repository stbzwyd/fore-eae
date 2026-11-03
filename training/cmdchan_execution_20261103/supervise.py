"""Adopt the live queue; restart only unexpected controller loss, never failed checks."""
from pathlib import Path
import datetime
import fcntl
import json
import os
import signal
import subprocess
import time

HERE=Path(__file__).resolve().parent
RUN=Path('/data/yandong_claude_xfer/fore_eae/validation/cmdchan_execution_20261103')

def read(p): return json.loads(p.read_text())
def ident(pid):
    try:
        fields=Path(f'/proc/{pid}/stat').read_text().split(') ',1)[1].split()
        return {'pid':pid,'start_ticks':int(fields[19]),'state':fields[0]}
    except FileNotFoundError: return None
def live(p):
    q=ident(p['pid']) if p else None
    return q and q['start_ticks']==p['start_ticks'] and q['state']!='Z'
def write(data):
    p=RUN/'SUPERVISOR.pending.json';p.write_text(json.dumps(data,indent=2)+'\n');p.replace(RUN/'SUPERVISOR.json')

def main():
    RUN.mkdir(parents=True,exist_ok=True)
    lock=(RUN/'supervisor.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    restarts=0;child=None
    while True:
        state=read(RUN/'STATE.json') if (RUN/'STATE.json').exists() else {}
        owner=state.get('owner')
        stamp=datetime.datetime.now(datetime.timezone.utc).isoformat()
        if state.get('status') in ('FAILED','COMPLETE'):
            write(dict(status='STOPPED_'+state['status'],utc=stamp,owner=ident(os.getpid()),queue=owner,restarts=restarts));return
        stale=(RUN/'STATE.json').exists() and time.time()-(RUN/'STATE.json').stat().st_mtime>1200
        if live(owner) and stale:
            os.kill(owner['pid'],signal.SIGTERM)
            write(dict(status='RESTART_STALE_CONTROLLER',utc=stamp,queue=owner,restarts=restarts));time.sleep(5);continue
        if not live(owner) and not (child and child.poll() is None):
            if restarts>=3:
                write(dict(status='RESTART_LIMIT',utc=stamp,restarts=restarts));return
            with (RUN/f'queue_restart_{time.time_ns()}.log').open('ab',buffering=0) as log:
                child=subprocess.Popen(['/usr/bin/python3','-u','-B',str(HERE/'queue.py'),'--run'],stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
            restarts+=1
        write(dict(status='RUNNING',utc=stamp,owner=ident(os.getpid()),queue=owner,restarts=restarts))
        time.sleep(20)

if __name__=='__main__': main()
