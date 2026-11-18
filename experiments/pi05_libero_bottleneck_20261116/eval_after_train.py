"""Finite 40x10 LIBERO handoff on A100-3. Eight shards, bottleneck then official."""
import dataclasses
from datetime import datetime, timezone
import fcntl
import json
from multiprocessing import Pipe
import os
from pathlib import Path
import socket
import subprocess
import sys
import time

from finite_chain import HERE, PYTHON, acquire, read

OUT = HERE / 'eval40x10'
MODELS = ('bottleneck', 'official')
SIM_PYTHON = HERE.parents[3] / 'shared/envs/libero-a100/bin/python'
FINAL = HERE / 'checkpoints/pi05_libero_bottleneck/bn32x32_base_s42_30k/30000'

def status(stage, model=None, workers=None, **extra):
    completed, successes = {}, {}
    for name in MODELS:
        rows = [read(path) for path in (OUT/name).glob('libero_*/*/*.json')]
        completed[name] = len(rows)
        successes[name] = sum(row['success'] for row in rows)
    workers = workers or {}
    value = dict(status=stage, model=model, dispatch_order=list(MODELS), completed=completed, successes=successes,
                 worker_pids={gpu: job.pid for gpu,job in workers.items() if job.poll() is None},
                 controller_pid=os.getpid(), utc=datetime.now(timezone.utc).isoformat(), **extra)
    tmp = OUT / 'STATUS.tmp'
    tmp.write_text(json.dumps(value, indent=2))
    tmp.replace(OUT / 'STATUS.json')
    return completed

def checkpoint(model):
    return Path(read(HERE/'PLAN.json')['official_baseline']) if model == 'official' else FINAL

def policy_config(model):
    import launch
    cfg = launch.configure()
    if model == 'official':
        # Mirrors the upstream pi05_libero config. The local training registry only contains RoboTwin presets.
        cfg = dataclasses.replace(cfg, model=launch.pi0_config.Pi0Config(pi05=True, action_horizon=10,
                                                                        discrete_state_input=False))
    return cfg

def simulator_environment(gpu):
    renderer_file = OUT / 'renderer.txt'
    renderer = renderer_file.read_text().strip() if renderer_file.exists() else 'nvidia-egl'
    if renderer == 'nvidia-egl':
        settings = dict(MUJOCO_EGL_DEVICE_ID=str(gpu),
                        __EGL_VENDOR_LIBRARY_FILENAMES='/usr/share/glvnd/egl_vendor.d/10_nvidia.json')
    elif renderer == 'llvmpipe':
        # A100-3 has eight DRM devices before Mesa's software device.
        settings = dict(CUDA_VISIBLE_DEVICES='', MUJOCO_EGL_DEVICE_ID='8', LIBGL_ALWAYS_SOFTWARE='1',
                        GALLIUM_DRIVER='llvmpipe', __EGL_VENDOR_LIBRARY_FILENAMES='/usr/share/glvnd/egl_vendor.d/50_mesa.json')
    else:
        raise ValueError(f'Unknown rendering backend: {renderer}')
    for model in MODELS:
        for prior in (OUT/model).glob('libero_*/*/*.json'):
            if read(prior)['renderer'] != renderer:
                raise RuntimeError('Rendering backend differs from existing scores')
    return dict(os.environ, MUJOCO_GL='egl', PYOPENGL_PLATFORM='egl', LIBERO_EVAL_RENDERER=renderer, **settings)

def worker(model, gpu):
    import launch
    from openpi.policies.policy_config import create_trained_policy
    from openpi_client import msgpack_numpy
    policy = create_trained_policy(policy_config(model),checkpoint(model))
    parent, child = Pipe(duplex=True)
    try:
        sim = subprocess.Popen([str(SIM_PYTHON), '-u', str(HERE/'eval_libero_rollout.py'), model,
                                str(gpu), str(child.fileno())], pass_fds=(child.fileno(),),
                               env=simulator_environment(gpu))
    finally:
        child.close()
    try:
        while True:
            try:
                payload = parent.recv_bytes()
            except EOFError:
                break
            request = msgpack_numpy.unpackb(payload)
            actions = policy.infer(request['observation'], noise=request['noise'])['actions']
            parent.send_bytes(msgpack_numpy.packb(actions))
    except BaseException:
        if sim.poll() is None:
            sim.terminate()
        raise
    finally:
        parent.close()
        sim.wait()
    if sim.returncode:
        raise RuntimeError(f'Simulator returned {sim.returncode}')

def wait_for_training():
    while not (HERE/'CHAIN_EXIT.json').exists():
        if 'FAILED' in read(HERE/'STATUS.json').get('status',''):
            raise RuntimeError('LIBERO training failed; see STATUS.json')
        status('WAIT_TRAINING_COMPLETE')
        time.sleep(30)
    if read(HERE/'CHAIN_EXIT.json').get('status') != 'COMPLETE' or read(HERE/'train30000_EXIT.json').get('returncode') != 0:
        raise RuntimeError('LIBERO training exited without completing 30000 steps')
    for model in MODELS:
        root = checkpoint(model)
        for item in ('params/_METADATA','assets/physical-intelligence/libero/norm_stats.json'):
            if not (root/item).is_file():
                raise FileNotFoundError(root/item)
    if not (FINAL/'_CHECKPOINT_METADATA').is_file():
        raise FileNotFoundError(FINAL/'_CHECKPOINT_METADATA')

def evaluate(handles):
    from eval_libero_scores import write

    for model in MODELS:
        if status('RUNNING',model)[model] == 400:
            write(out=OUT)
            continue
        jobs = {}
        for gpu in range(8):
            env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu), XLA_PYTHON_CLIENT_MEM_FRACTION='.65',
                       OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='1',
                       TOKENIZERS_PARALLELISM='false', WANDB_MODE='disabled')
            env.pop('JAX_PLATFORMS',None)
            with (OUT/f'{model}_gpu{gpu}.log').open('a') as log:
                jobs[gpu] = subprocess.Popen([PYTHON, '-u', __file__, model, str(gpu)],
                        env=env, cwd=HERE, stdout=log, stderr=subprocess.STDOUT,
                        pass_fds=tuple(f.fileno() for f in handles))
        while any(job.poll() is None for job in jobs.values()):
            status('RUNNING',model,jobs, failed_shards={g:p.returncode for g,p in jobs.items() if p.returncode})
            time.sleep(20)
        failed = {g:p.returncode for g,p in jobs.items() if p.returncode}
        if failed or status('RUNNING',model)[model] != 400:
            raise RuntimeError(f'{model} incomplete. Exit codes {failed}. See per-shard logs.')
        write(out=OUT)
    status('COMPLETE')

def watch():
    if socket.gethostname() != 'deepx-a100-40g-3':
        raise RuntimeError('Approved LIBERO batch runs on A100-3')
    with (OUT/'watch.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        try:
            wait_for_training()
            scenes = read(OUT/'scenes.json')
            if len(scenes) != 40 or any(len(r['initial_state_sha256']) != 10 for r in scenes):
                raise ValueError('Paired scene preflight incomplete')
            handles = acquire()
            while not handles:
                status('WAIT_EIGHT_FREE_A100')
                time.sleep(15)
                handles = acquire()
            try:
                evaluate(handles)
            finally:
                for f in handles:
                    f.close()
        except BaseException as exc:
            state = read(OUT/'STATUS.json')
            status('FAILED',state.get('model'), error=f'{type(exc).__name__}: {exc}')
            raise

if __name__ == '__main__':
    if sys.argv[1:] == ['watch']:
        watch()
    elif len(sys.argv) == 3 and sys.argv[1] in MODELS and int(sys.argv[2]) in range(8):
        worker(sys.argv[1],int(sys.argv[2]))
    else:
        raise SystemExit('Use watch or {official,bottleneck} <GPU 0–7>')
