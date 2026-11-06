"""Finite requested extra videos on spare A100-2 GPUs, behind all live work."""
import concurrent.futures,fcntl,json,os,socket,subprocess,sys,time
from pathlib import Path
HERE=Path(__file__).resolve().parent;E=HERE.parents[1]

def group(gpu,jobs):
    sys.path.insert(0,str(E/'eval'));import eae_launch
    handles=[]
    for root in [E/'validation/gpu_pool_20261104/host_gpu_locks'/socket.gethostname(),E/'validation/a100_pool_20261104/locks'/socket.gethostname()]:
        root.mkdir(exist_ok=True,parents=True);f=(root/f'gpu{gpu}.lock').open('a');fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB);handles.append(f)
    used=int(subprocess.check_output(['nvidia-smi','-i',str(gpu),'--query-gpu=memory.used','--format=csv,noheader,nounits'],text=True))
    active=subprocess.check_output(['nvidia-smi','-i',str(gpu),'--query-compute-apps=pid','--format=csv,noheader'],text=True).strip()
    assert used<=256 and not active,(gpu,used,active)
    env=eae_launch.sim_environment(eae_launch.clean_environment(),gpu);env['OMP_NUM_THREADS']='2'
    results=[]
    for model,ep in jobs:
        out=HERE/f'scene{ep:03d}_{model}_failure'
        if (out/'replay_result.json').exists():continue
        with (HERE/f'extra_{model}_{ep:03d}.log').open('ab') as log:
            p=subprocess.Popen([str(eae_launch.SIM),'-B','-u',str(HERE/'replay.py'),'--worker',model,'--episode',str(ep),'--gpu',str(gpu)],env=env,stdout=log,stderr=subprocess.STDOUT,stdin=subprocess.DEVNULL,pass_fds=tuple(f.fileno() for f in handles))
        results.append(dict(model=model,episode=ep,pid=p.pid,gpu=gpu,exitcode=p.wait()))
    for f in handles:f.close()
    return results

def main():
    assert socket.gethostname()=='deepx-a100-40g-2'
    lock=(HERE/'extra_batch.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
        futures=[pool.submit(group,4,[('bottleneck42',1),('b0',1)]),pool.submit(group,7,[('bottleneck42',7),('bottleneck42',10)])]
        rows=[f.result() for f in futures]
    (HERE/'EXTRA_COMPLETE.json').write_text(json.dumps(rows,indent=2)+'\n')

if __name__=='__main__':main()
