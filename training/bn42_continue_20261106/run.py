"""Durable A100-2 allocation; never touch other users or existing evaluators."""
import fcntl,json,os,socket,subprocess,sys,time,datetime
from pathlib import Path
HERE=Path(__file__).resolve().parent;E=HERE.parents[1];W=HERE/'runtime'

def put(name,value):
    p=W/name;t=p.with_suffix('.tmp');t.write_text(json.dumps(value,indent=2)+'\n');t.replace(p)

def main():
    assert socket.gethostname()=='deepx-a100-40g-2'
    W.mkdir(exist_ok=True,parents=True)
    guard=(W/'owner.lock').open('a');fcntl.flock(guard,fcntl.LOCK_EX|fcntl.LOCK_NB)
    handles=[guard]
    for gpu in range(4):
        for root in [E/'validation/gpu_pool_20261104/host_gpu_locks'/socket.gethostname(),E/'validation/a100_pool_20261104/locks'/socket.gethostname()]:
            root.mkdir(exist_ok=True,parents=True);f=(root/f'gpu{gpu}.lock').open('a');fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB);handles.append(f)
    rows=subprocess.check_output(['nvidia-smi','--query-gpu=index,uuid,memory.used','--format=csv,noheader,nounits'],text=True)
    busy=subprocess.check_output(['nvidia-smi','--query-compute-apps=gpu_uuid','--format=csv,noheader'],text=True).splitlines()
    for line in rows.splitlines():
        i,u,m=[x.strip() for x in line.split(',')]
        if int(i)<4:assert int(m)<=256 and u not in busy,(i,m)
    env=dict(os.environ,CUDA_VISIBLE_DEVICES='0,1,2,3',OMP_NUM_THREADS='8',WANDB_MODE='disabled',
        CRAFT_PROGRESS_PATH=str(W/'STEP.json'),PYTHONDONTWRITEBYTECODE='1')
    cmd=['/data/yandong.wang/workspace/shared/envs/openpi-fore-v2/bin/python','-B','-u',str(HERE/'launch.py')]
    with (W/'train.log').open('ab') as log:
        child=subprocess.Popen(cmd,env=env,stdout=log,stderr=subprocess.STDOUT,stdin=subprocess.DEVNULL,pass_fds=tuple(f.fileno() for f in handles))
    put('STARTED.json',dict(pid=child.pid,command=cmd,host=socket.gethostname(),gpus=list(range(4))))
    while child.poll() is None:
        step=json.loads((W/'STEP.json').read_text()) if (W/'STEP.json').exists() else {}
        put('CURRENT.json',dict(status='RUNNING',pid=child.pid,step=step.get('step'),metrics=step.get('metrics'),utc=datetime.datetime.now(datetime.timezone.utc).isoformat()))
        time.sleep(20)
    put('EXIT.json',dict(returncode=child.returncode,utc=datetime.datetime.now(datetime.timezone.utc).isoformat()))
    return child.returncode

if __name__=='__main__':raise SystemExit(main())
