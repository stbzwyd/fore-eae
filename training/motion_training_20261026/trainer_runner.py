"""One trainer intent and durable exit evidence; no recipe changes."""
import argparse
import datetime as dt
import fcntl
import hashlib
import json
import os
from pathlib import Path
import subprocess

def atomic(path,value):
    tmp=path.with_suffix('.tmp')
    with tmp.open('w') as f:json.dump(value,f,indent=2);f.write('\n');f.flush();os.fsync(f.fileno())
    os.replace(tmp,path)
def main():
    parser=argparse.ArgumentParser();parser.add_argument('--job-file',type=Path,required=True);a=parser.parse_args()
    job=a.job_file.parent;value=json.loads(a.job_file.read_text())
    with (job/'execution.lock').open('a+') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if (job/'STARTED.json').exists() or (job/'EXIT.json').exists():raise RuntimeError('one trainer attempt only')
        log=Path(value['log']);log.parent.mkdir(parents=True,exist_ok=True)
        atomic(job/'STARTED.json',dict(pid=os.getpid(),argv=value['argv'],utc=dt.datetime.now(dt.timezone.utc).isoformat()))
        env=dict(os.environ,EAE_SMOKE_AUDIT_DIR=str(job/'mixed_data')) if '--smoke-steps' in value['argv'] else dict(os.environ)
        with log.open('x') as out:
            process=subprocess.Popen(value['argv'],stdin=subprocess.DEVNULL,stdout=out,stderr=subprocess.STDOUT,env=env)
            code=process.wait()
        atomic(job/'EXIT.json',dict(returncode=code,trainer_pid=process.pid,command_sha256=hashlib.sha256(a.job_file.read_bytes()).hexdigest(),utc=dt.datetime.now(dt.timezone.utc).isoformat()))
        return code
if __name__=='__main__':raise SystemExit(main())
