"""Lease owner launches a pinned policy server and its matching simulation worker."""
import os
from rgb_order import DIRECTIONAL, RGB
import socket
import subprocess
import sys
import time
from suite import E, HERE, OLD, REORDER, OUT, PANEL, atomic, now, read, sha, directory, taskcmd_reference, mandatory_cells, cells

sys.path.insert(0,str(E/'eval'))
import eae_launch

def run(condition, model, task, gpu):
    if (condition, model, task) not in mandatory_cells() + cells('taskcmd'):
        raise ValueError(f'Cell retired or outside current dispatch: {condition}/{model}/{task}')
    receipt = read(OUT/'EXPERT_ACCEPTANCE.json')
    if receipt.get('status') != 'PASS':
        raise RuntimeError('Expert acceptance is not PASS')
    if receipt['monitor_sha256'] != sha(HERE/'semantic_monitor.py'):
        raise RuntimeError('Semantic monitor differs from the accepted expert replay')
    if condition == "goalstep" and task == "click_bell":
        from bell_expert_gate import permitted
        if not permitted():
            raise RuntimeError("Bell goalstep requires the separate 10/10 expert PASS")
    root = directory(condition,model,task)
    root.mkdir(parents=True,exist_ok=True)
    (root/'logs').mkdir(exist_ok=True)
    ids = set(range(50))
    if condition == DIRECTIONAL and task != RGB:
        raise ValueError(f'{DIRECTIONAL} only applies to {RGB}')
    if condition in ('reorder', DIRECTIONAL):
        feasible = read(REORDER/'experts'/task/'FEASIBILITY_COMPLETE.json')
        assert feasible.get('complete') and set(feasible['episodes'])==ids
    if condition == 'taskcmd':
        ids.difference_update(taskcmd_reference(model,task))
    port = 30350 + gpu
    job = dict(PANEL['models'][model],model=model,task=task,condition=condition,port=port,
               episodes=sorted(ids),host=socket.gethostname(),gpu=gpu,runtime=str(root),
               out=str(root),step=30000 if model=='B0' else 9000)
    atomic(root/'JOB.json',job)
    # Reuse the pinned native stepcmd policy server. Its input contract uses the
    # existing 'taskcmd' name. The simulation condition is in a separate file.
    atomic(root/'POLICY.json',dict(job,condition='taskcmd'))
    from pathlib import Path
    norm = Path(job['checkpoint'])/'assets/fore/robotwin2_clean50x50_official_pi05/norm_stats.json'
    atomic(root/'official_registration.json',dict(checkpoint=job['checkpoint'],norm_stats_sha256=sha(norm)))
    atomic(root/'official_launcher_ready.json',dict(ready=True,source='claude-semantic-step-gate-20261118'))
    ready = root/'server_ready.json'
    if ready.exists():
        ready.rename(root/f'server_ready.{time.time_ns()}.json')
    env = dict(eae_launch.clean_environment(), FORE_REUSE50_JOB=str(root/'POLICY.json'), SEMANTIC_JOB=str(root/'JOB.json'))
    fds = tuple(int(fd) for fd in os.environ['CRAFT_LOCK_FDS'].split(','))
    stamp = time.time_ns()
    with (root/f'policy.{stamp}.log').open('w') as policylog, (root/f'worker.{stamp}.log').open('w') as workerlog:
        server = subprocess.Popen([str(eae_launch.JAX),'-Bu',str(E/'eval/stepcmd_closedloop_20261117/serve.py'),
                    '--checkpoint',job['checkpoint'],'--port',str(port),'--ready',str(ready)],
                    cwd=E,env=dict(env,CUDA_VISIBLE_DEVICES=str(gpu),JAX_PLATFORMS='cuda',XLA_PYTHON_CLIENT_PREALLOCATE='false'),
                    pass_fds=fds,stdout=policylog,stderr=subprocess.STDOUT)
        worker = None
        try:
            started = time.monotonic()
            while not ready.exists():
                if server.poll() is not None or time.monotonic()-started>3600:
                    raise RuntimeError(f'Problem starting policy: {policylog.name}')
                time.sleep(3)
            worker = subprocess.Popen([str(eae_launch.SIM),'-Bu',str(HERE/'worker.py')],
                      cwd=E,env=eae_launch.sim_environment(env,gpu),pass_fds=fds,
                      stdout=workerlog,stderr=subprocess.STDOUT)
            while worker.poll() is None:
                if server.poll() is not None:
                    raise RuntimeError(f'Policy exited: {policylog.name}')
                time.sleep(5)
            if worker.returncode:
                raise RuntimeError(f'Worker exited {worker.returncode}: {workerlog.name}')
            actual = {int(p.parent.name[7:]) for p in (root/'episodes'/task).glob('episode*/result.json')}
            if actual != ids:
                raise RuntimeError(f'Panel mismatch: missing {sorted(ids-actual)}, extra {sorted(actual-ids)}')
            atomic(root/'COMPLETE.json',dict(utc=now(),complete=True,new_episodes=len(actual),reused=50-len(actual)))
        finally:
            for child in (worker,server):
                if child and child.poll() is None:
                    child.terminate()
                    try:
                        child.wait(timeout=20)
                    except subprocess.TimeoutExpired:
                        child.kill()
                        child.wait()
if __name__ == '__main__':
    run(sys.argv[1],sys.argv[2],sys.argv[3],int(sys.argv[4]))
