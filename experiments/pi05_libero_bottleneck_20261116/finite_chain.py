"""One finite authorized chain: data -> 8-card smoke50 -> 30k training.

No restart of failed trainers and no legacy experiments. CPU waits never reserve GPUs.
"""
import datetime
import fcntl
import json
import os
from pathlib import Path
import socket
import subprocess
import time

HERE = Path(__file__).resolve().parent
E = HERE.parent/'20261020_eae'
PYTHON = '/data/yandong.wang/workspace/shared/envs/openpi-fore-v2/bin/python'


def read(p):
    return json.loads(p.read_text()) if p.exists() else {}


def state(status, **extra):
    value = read(HERE/'PLAN.json')
    value.update(status=status, utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
                 controller_pid=os.getpid())
    value.update(extra)
    tmp = HERE/'STATUS.queue.pending.json'
    tmp.write_text(json.dumps(value, indent=2)); os.replace(tmp, HERE/'STATUS.json')


def acquire():
    paths = [E/'validation/gpu_pool_20261104/host_gpu_locks'/socket.gethostname()/f'gpu{g}.lock'
             for g in range(8)]
    paths += [E/'validation/recovery_20261026'/f'gpu{g}.lock' for g in range(8)]
    handles = []
    try:
        for p in paths:
            p.parent.mkdir(parents=True, exist_ok=True)
            f = p.open('a'); handles.append(f)
            fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        memory = subprocess.check_output(['nvidia-smi','--query-gpu=memory.used',
                                         '--format=csv,noheader,nounits'],text=True)
        processes = subprocess.check_output(['nvidia-smi','--query-compute-apps=pid',
                                            '--format=csv,noheader,nounits'],text=True)
        if processes.strip() or len(memory.splitlines()) != 8 or any(int(x)>256 for x in memory.splitlines()):
            raise BlockingIOError('Cards occupied')
        return handles
    except BlockingIOError:
        for f in handles: f.close()
        return []
    except Exception:
        for f in handles: f.close()
        raise


def main():
    assert socket.gethostname() == 'deepx-a100-40g-3'
    with (HERE/'queue.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if (HERE/'CHAIN_EXIT.json').exists():
            raise RuntimeError('Finite chain already terminated; do not repeat')
        while not (HERE/'DATA_READY.json').exists():
            if read(HERE/'STATUS.json').get('status') == 'DATA_PREPARATION_FAILED':
                return
            time.sleep(30)
        # Data writer ends before queue owns STATUS. Configuration is checked again.
        env = dict(os.environ, PYTHONUNBUFFERED='1', JAX_PLATFORMS='cpu', CUDA_VISIBLE_DEVICES='')
        state('CHECKING_LIBERO_CONFIGURATION')
        with (HERE/'config_final.log').open('x') as log:
            result = subprocess.run([PYTHON, str(HERE/'launch.py'), '--mode','inspect'],
                                    env=env, stdout=log, stderr=subprocess.STDOUT)
        if result.returncode or read(HERE/'CONFIG_CHECK.json').get('status') != 'CONFIG_PASS':
            state('CONFIGURATION_FAILED'); return
        state('WAITING_FOR_EIGHT_FREE_A100_CARDS')
        handles = acquire()
        while not handles:
            time.sleep(30); handles = acquire()
        try:
            env.pop('JAX_PLATFORMS', None)
            env.update(CUDA_VISIBLE_DEVICES='0,1,2,3,4,5,6,7',
                       XLA_PYTHON_CLIENT_MEM_FRACTION='.90', WANDB_MODE='disabled')
            for stage in ['smoke50','train30000']:
                argv = [PYTHON,'-u',str(HERE/'launch.py'),'--mode','train']
                if stage=='smoke50': argv.append('--smoke')
                with (HERE/(stage+'.log')).open('x') as log:
                    child=subprocess.Popen(argv,cwd=HERE,env=env,stdin=subprocess.DEVNULL,
                        stdout=log,stderr=subprocess.STDOUT,
                        pass_fds=tuple(f.fileno() for f in handles))
                    while child.poll() is None:
                        state('SMOKE_RUNNING' if stage=='smoke50' else 'TRAINING_RUNNING',
                              training_started=stage=='train30000', trainer_pid=child.pid,
                              phase=stage, gpu_indices=list(range(8)), progress=read(HERE/'STEP.json'))
                        time.sleep(20)
                receipt=dict(stage=stage, returncode=child.returncode,
                             utc=datetime.datetime.now(datetime.timezone.utc).isoformat())
                (HERE/(stage+'_EXIT.json')).write_text(json.dumps(receipt,indent=2))
                if child.returncode:
                    state('FAILED_'+stage.upper(), **receipt)
                    (HERE/'CHAIN_EXIT.json').write_text(json.dumps(receipt)); return
            state('TRAINING_COMPLETE', training_started=True)
            (HERE/'CHAIN_EXIT.json').write_text(json.dumps({'status':'COMPLETE'}))
        finally:
            for f in handles: f.close()


if __name__ == '__main__':
    try:
        main()
    except Exception as exc:
        state('QUEUE_FAILED', error=type(exc).__name__+': '+str(exc))
        raise
