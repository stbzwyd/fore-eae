"""Start exactly one finite model dispatcher on A100-2. The expert gate controls all GPU work."""
import fcntl
import os
import socket
import subprocess
import sys
from suite import OUT, HERE, E, atomic, now, read

def main():
    assert socket.gethostname() == 'deepx-a100-40g-2'
    OUT.mkdir(parents=True,exist_ok=True)
    with (OUT/'controller.lock').open('a') as lock:
        try:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:
            print('Already monitoring the semantic suite')
            return
        fcntl.flock(lock,fcntl.LOCK_UN)
        with (OUT/'controller.log').open('a') as log:
            p = subprocess.Popen([sys.executable,'-Bu',str(HERE/'controller.py')],cwd=E,
                    stdout=log,stderr=subprocess.STDOUT,stdin=subprocess.DEVNULL,start_new_session=True)
        atomic(OUT/'CONTROLLER_STARTED.json',dict(utc=now(),host=socket.gethostname(),pid=p.pid))
    print('Semantic suite controller',p.pid)

if __name__=='__main__':
    main()
