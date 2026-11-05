"""Durable single attempt; only owns the native subprocess it starts."""
import argparse
import datetime as dt
import json
import os
import fcntl
from pathlib import Path
import subprocess
import socket

HERE=Path(__file__).resolve().parent
PYTHON=Path('/data/yandong.wang/workspace/shared/envs/openpi-fore-v2/bin/python')
SHARED=Path('/data/yandong.wang/workspace/fore/h20_shared_20261104')
CANONICAL=Path('/data/yandong.wang/workspace/fore/v2/runs/20261020_eae')


def main():
    p=argparse.ArgumentParser();p.add_argument('--job',type=Path,required=True);p.add_argument('--gpu',required=True);a=p.parse_args()
    folder=a.job.parent
    lockpath=SHARED/'validation/gpu_pool_20261104/host_gpu_locks'/socket.gethostname()/('gpu'+a.gpu+'.lock')
    lockpath.parent.mkdir(parents=True,exist_ok=True)
    child=None
    with lockpath.open('a') as lease:
        try:fcntl.flock(lease,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:code=75
        else:
            with (folder/'native.log').open('ab') as out:
                command=['bash',str(SHARED/'validation/gpu_pool_20261104/bootstrap/legacy_namespace.sh'),'h20-4',
                         str(PYTHON),'-B','-u',str(CANONICAL/'eval/blind_prompt_20261105/launch.py'),
                         '--job',str(a.job),'--gpus',a.gpu,'--sims-per-gpu','2']
                child=subprocess.Popen(command,stdin=subprocess.DEVNULL,stdout=out,stderr=subprocess.STDOUT,
                                       pass_fds=(lease.fileno(),))
                code=child.wait()
    value=dict(returncode=code,finished_utc=dt.datetime.now(dt.timezone.utc).isoformat(),native_pid=child.pid if child else None)
    tmp=folder/f'EXIT.{os.getpid()}.tmp';tmp.write_text(json.dumps(value,indent=2)+'\n');tmp.replace(folder/'EXIT.json')
    return code


if __name__=='__main__':raise SystemExit(main())
