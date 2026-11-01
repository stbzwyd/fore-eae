"""Keep a trainer's exit status durable even if the queue controller restarts."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import time


def main():
    p=argparse.ArgumentParser();p.add_argument('--directory',type=Path,required=True)
    p.add_argument('command',nargs=argparse.REMAINDER);a=p.parse_args()
    command=a.command[1:] if a.command[:1]==['--'] else a.command
    if (a.directory/'EXIT.json').exists():raise FileExistsError('Trainer exit already recorded')
    fds=tuple(int(x) for x in os.environ.get('CRAFT_LOCK_FDS','').split(',') if x)
    child=subprocess.Popen(command,stdin=subprocess.DEVNULL,pass_fds=fds)
    with (a.directory/'TRAINER_PID.json').open('x') as f:
        json.dump(dict(pid=child.pid,argv=command,started_epoch=time.time()),f,indent=2)
    rc=child.wait()
    tmp=a.directory/'EXIT.pending.json'
    tmp.write_text(json.dumps(dict(returncode=rc,finished_epoch=time.time(),trainer_pid=child.pid)))
    tmp.replace(a.directory/'EXIT.json')
    return rc


if __name__=='__main__':raise SystemExit(main())
