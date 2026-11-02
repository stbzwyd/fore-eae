"""One finite H20-3 diagnostic job; no retry, no training/eval registration."""
from pathlib import Path
import datetime,fcntl,json,os,signal,socket,subprocess,time
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[1]

def now():return datetime.datetime.now(datetime.timezone.utc).isoformat()
def identity(pid):
    p=Path('/proc')/str(pid)
    return dict(pid=pid,start_ticks=int((p/'stat').read_text().rsplit(')',1)[1].split()[19]),
        argv=(p/'cmdline').read_bytes().decode().split('\0')[:-1])
def atomic(path,value):
    temp=path.with_name(path.name+'.pending');temp.write_text(json.dumps(value,indent=2)+'\n');temp.replace(path)

def main():
    assert socket.gethostname()=='dsw-256310-866b558db4-kvnfm','H20-3 only'
    locks=[]
    for directory in [ROOT/'validation',ROOT/'validation/recovery_20261026']:
        directory.mkdir(parents=True,exist_ok=True)
        f=(directory/'gpu0.lock').open('a');fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB);locks.append(f)
    rows=subprocess.check_output(['nvidia-smi','--query-gpu=index,uuid,memory.used,memory.total','--format=csv,noheader,nounits'],text=True)
    gpu=[x.strip() for x in rows.splitlines()[0].split(',')]
    apps=subprocess.check_output(['nvidia-smi','--query-compute-apps=pid,gpu_uuid','--format=csv,noheader,nounits'],text=True)
    assert gpu[0]=='0' and int(gpu[2])<=256 and int(gpu[3])>=80000 and gpu[1] not in apps,'GPU0 must be empty'
    command=['/data/yandong.wang/workspace/shared/envs/openpi-fore-v2/bin/python','-u','-B',str(HERE/'replay_qualified.py')]
    log=HERE/'H20_REPLAY_attempt1.log'
    env=dict(os.environ,CUDA_VISIBLE_DEVICES='0',CRAFT_DIAG_APPROVED_EMPTY_GPU='1',PYTHONDONTWRITEBYTECODE='1')
    with log.open('x') as out:
        child=subprocess.Popen(command,stdin=subprocess.DEVNULL,stdout=out,stderr=subprocess.STDOUT,env=env,
            pass_fds=tuple(f.fileno() for f in locks))
        who=identity(child.pid);start=time.monotonic()
        atomic(HERE/'H20_STARTED.json',dict(status='RUNNING',owner=identity(os.getpid()),child=who,utc=now(),gpu=0,log=str(log),max_updates=2))
        while child.poll() is None:
            atomic(HERE/'H20_HEARTBEAT.json',dict(status='RUNNING',owner=identity(os.getpid()),child=who,utc=now(),elapsed_s=time.monotonic()-start,
                update_reports=sorted(p.name for p in (HERE/'h20_replay_attempt1').glob('UPDATE_*.json'))))
            if time.monotonic()-start>7200:
                if identity(child.pid)==who:os.kill(child.pid,signal.SIGTERM)
                child.wait(timeout=60);break
            time.sleep(20)
        terminal=dict(status='COMPLETE' if child.returncode==0 else 'NEEDS_ATTENTION',returncode=child.returncode,
            utc=now(),owner=identity(os.getpid()),child=who,elapsed_s=time.monotonic()-start,log=str(log))
        atomic(HERE/'H20_TERMINAL.json',terminal)
        atomic(HERE/'H20_HEARTBEAT.json',terminal)
    for f in locks:f.close()

if __name__=='__main__':main()
