"""Adopt the one finite CF sender; bounded recovery, no fresh authentication."""
from pathlib import Path
import datetime, fcntl, json, os, signal, subprocess, time

H=Path(__file__).resolve().parent


def read(path):
    try:return json.loads(path.read_text())
    except (FileNotFoundError,ValueError):return {}


def put(value):
    p=H/'WATCHDOG.json';q=p.with_suffix('.tmp');q.write_text(json.dumps(dict(value,utc=datetime.datetime.now(datetime.timezone.utc).isoformat()),indent=2)+'\n');q.replace(p)


def owns(pid):
    try:
        p=Path('/proc',str(pid))
        args=(p/'cmdline').read_bytes().decode().split('\0')
        return p.stat().st_uid==os.getuid() and str(H/'send_extra26.py') in args and '--start' not in args
    except (OSError,UnicodeError):return False


def main():
    with (H/'watchdog.lock').open('a') as guard:
        fcntl.flock(guard,fcntl.LOCK_EX|fcntl.LOCK_NB)
        for recovery in range(4):
            if (H.parent/'DATA_TRANSFER_READY.json').exists():put(dict(status='READY',recoveries=recovery));return
            started=read(H/'STARTED.json');pid=started.get('pid')
            if not owns(pid):
                if recovery==3:break
                r=subprocess.run(['/usr/bin/python3','-B',str(H/'send_extra26.py'),'--host','h20-3','--start'],capture_output=True,text=True)
                if r.returncode:put(dict(status='START_FAILED',returncode=r.returncode,error=r.stderr[-1000:]));return
                started=read(H/'STARTED.json');pid=started['pid']
            born=time.time()
            while owns(pid):
                current=read(H/'CURRENT.json')
                stamp=(H/'CURRENT.json').stat().st_mtime if (H/'CURRENT.json').exists() else born
                put(dict(status='WATCHING',sender_pid=pid,watchdog_pid=os.getpid(),recoveries=recovery,sender_status=current.get('status')))
                if time.time()-max(stamp,born)>1200:
                    if owns(pid):os.kill(pid,signal.SIGTERM)
                    break
                time.sleep(20)
            if (H.parent/'DATA_TRANSFER_READY.json').exists():put(dict(status='READY',recoveries=recovery));return
            time.sleep(20)
        put(dict(status='NEEDS_ATTENTION',reason='Finite sender and bounded recoveries exhausted',recoveries=3))


if __name__=='__main__':main()
