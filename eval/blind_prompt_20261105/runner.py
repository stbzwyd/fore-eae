"""Durable single attempt; only owns the native subprocess it starts."""
import argparse
import datetime as dt
import json
import os
from pathlib import Path
import subprocess

HERE=Path(__file__).resolve().parent
PYTHON=Path('/data/yandong.wang/workspace/shared/envs/openpi-fore-v2/bin/python')


def main():
    p=argparse.ArgumentParser();p.add_argument('--job',type=Path,required=True);p.add_argument('--gpu',required=True);a=p.parse_args()
    folder=a.job.parent
    with (folder/'native.log').open('ab') as out:
        child=subprocess.Popen([str(PYTHON),'-B','-u',str(HERE/'launch.py'),'--job',str(a.job),'--gpus',a.gpu,'--sims-per-gpu','2'],stdin=subprocess.DEVNULL,stdout=out,stderr=subprocess.STDOUT)
        code=child.wait()
    value=dict(returncode=code,finished_utc=dt.datetime.now(dt.timezone.utc).isoformat(),native_pid=child.pid)
    tmp=folder/f'EXIT.{os.getpid()}.tmp';tmp.write_text(json.dumps(value,indent=2)+'\n');tmp.replace(folder/'EXIT.json')
    return code


if __name__=='__main__':raise SystemExit(main())
