"""Evaluate one frozen task with the historical execute50 worker and r0 action noise."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import signal
import socket
import subprocess
import sys
import time

HERE = Path(__file__).resolve().parent
E = HERE.parents[1]
NATIVE = E / 'eval/bigdiff_rep1_20261116'
HIST = E.parent / '20261019_pi05_control_confirmation/evaluation/checkpoint030000_all50'
R0 = 'numpy_seedsequence_42_scene_episode_call_v1'
sys.path.insert(0, str(E / 'eval'))
import eae_launch


def load(p):
    return json.loads(Path(p).read_bytes())


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def frozen_task(config, arm, task):
    if task in config['tasks']:
        return config['tasks'][task]
    status = load(HERE/'evaluation/STATUS.json')
    if (arm != 'sup_s42' or not status.get('qualified_for_50x100') or
            any(not load(HERE/'evaluation'/name)['passed'] for name in ('G1.json','G2.json')) or
            load(HERE/'evaluation/G3.json')['status'] != 'PASS'):
        raise ValueError('Full benchmark requires the three registered gates')
    source = load(config['source_contract'])['panels'][task]
    return {'panel_path': source['path'], 'sha256': source['sha256']}


def child(role, *, task_lookup=frozen_task):
    sys.path.insert(0, str(NATIVE))
    import common50 as native
    job = native.JOB
    cfg = load(HERE / 'EVAL_CONTRACT.json')['whole_task']
    panel = task_lookup(cfg,job['model'],job['task'])
    def check_sources():
        if sha(cfg['source_contract']) != cfg['source_contract_sha256'] or sha(panel['panel_path']) != panel['sha256']:
            raise ValueError('Frozen evaluation panel changed')
        if (job['noise_contract'],job['replicate'],job['episodes']) != (R0,0,list(range(100))):
            raise ValueError('Unexpected wrist benchmark settings')
        return load(native.HERE / 'official_launcher_ready.json')
    native.source_check = check_sources
    native.MODE = 'WRIST_SUPPLEMENT_HISTORICAL_R0'
    if role == 'serve':
        sys.path.insert(0, str(E/'training/scaleup_20261104'))
        import serve_scale
        if job['model'] == 'sup_s42':
            from supplement_serve import install_supplement
            serve_scale.install = lambda interface: install_supplement()
        import serve
        serve.main()
        return
    import worker
    sys.path.insert(0, str(HIST))
    from official_adapter import noise
    import official_audit
    worker.noise = official_audit.noise = noise
    native_identity = worker.identity
    def identity(scene, registration):
        row = native_identity(scene, registration)
        row['comparison_scope'] = job.get('comparison_scope', 'wrist supplement vs matched continuation, fixed 12 tasks, r0')
        return row
    worker.identity = identity
    def existing(scene, registration):
        path = native.episode_dir(scene)/'result.json'
        if not path.exists():
            return None
        row = load(path)
        expected = identity(scene, registration)
        if not row.get('complete') or any(row.get(k) != expected[k] for k in
                                          ('task','episode','seed','language','checkpoint','model','interface','registration_sha256',
                                           'norm_stats_sha256','replicate','noise_contract','execute_steps','step')):
            raise ValueError(f'Incompatible prior result {path}')
        return row
    worker.existing = existing
    worker.main()


def evaluate(args, *, hosts=('deepx-a100-40g-1',), task_lookup=frozen_task,
             entrypoint=__file__, port_base=57000, comparison_scope=None, lock_fds=()):
    if socket.gethostname() not in hosts:
        raise RuntimeError('Evaluation was assigned to A100-1')
    config = load(HERE/'EVAL_CONTRACT.json')['whole_task']
    task = args.task
    task_lookup(config,args.arm,task)
    if args.checkpoint.name != '3000' or args.checkpoint.parent.name != 'wrist_supplement_20261119_'+args.arm:
        raise ValueError('Require a registered task and final 3000-step checkpoint')
    root = args.out.resolve()
    pin = root/'REGISTRATION.json'
    job = dict(model=args.arm, interface='wrist_supplement' if args.arm=='sup_s42' else 'bottleneck',
               checkpoint=str(args.checkpoint.resolve()), step=3000,total_optimizer_updates=13000, replicate=0,
               host=socket.gethostname(),historical_contract=config['source_contract'],task=task,episodes=list(range(100)),
               out=str(root),noise_contract=R0,stage='all',historical_contract_sha256=config['source_contract_sha256'])
    if comparison_scope is not None:
        job['comparison_scope'] = comparison_scope
    root.mkdir(exist_ok=True,parents=True)
    if pin.exists() and load(pin)!=job:
        raise ValueError(f'Incompatible registration {pin}')
    if not pin.exists():
        eae_launch.atomic(pin,job)
    runtime=root/'attempts'/str(time.time_ns())
    runtime.mkdir(exist_ok=False,parents=True)
    (runtime/'logs').mkdir()
    port=port_base+args.gpu
    job.update(port=port,runtime=str(runtime),immutable_descriptor_sha256=sha(pin))
    eae_launch.atomic(runtime/'JOB.json',job)
    norm=args.checkpoint/'assets/fore/robotwin2_clean50x50_official_pi05/norm_stats.json'
    eae_launch.atomic(runtime/'official_registration.json',dict(checkpoint=job['checkpoint'],norm_stats_sha256=sha(norm),step=3000,descriptor_sha256=sha(pin)))
    eae_launch.atomic(runtime/'official_launcher_ready.json',dict(ready=True,source_contract=config['source_contract_sha256']))
    env=dict(eae_launch.clean_environment(),FORE_REUSE50_JOB=str(runtime/'JOB.json'))
    ready=runtime/'server_ready.json'
    def stop_signal(*_):
        raise InterruptedError('Owned wrist evaluation stopped')
    signal.signal(signal.SIGTERM,stop_signal)
    with (runtime/'server.log').open('a') as log, (runtime/'worker.log').open('a') as simlog:
        server=subprocess.Popen([str(eae_launch.JAX),'-Bu',entrypoint,'serve','--checkpoint',job['checkpoint'],'--port',str(port),'--ready',str(ready)],
                                env=dict(env,CUDA_VISIBLE_DEVICES=str(args.gpu),JAX_PLATFORMS='cuda',XLA_PYTHON_CLIENT_PREALLOCATE='false'),
                                stdout=log,stderr=subprocess.STDOUT,cwd=E,pass_fds=lock_fds)
        sim=None
        try:
            started=time.monotonic()
            while not ready.exists():
                if server.poll() is not None or time.monotonic()-started>3600:
                    raise RuntimeError(f'Policy failed to start; see {log.name}')
                time.sleep(3)
            sim=subprocess.Popen([str(eae_launch.SIM),'-Bu',entrypoint,'worker','--stage','all','--shard','0','--port',str(port)],
                                 env=eae_launch.sim_environment(env,args.gpu),stdout=simlog,stderr=subprocess.STDOUT,cwd=E,pass_fds=lock_fds)
            while sim.poll() is None:
                if server.poll() is not None:
                    raise RuntimeError(f'Policy exited before simulation; see {log.name}')
                time.sleep(3)
            if sim.returncode:
                raise RuntimeError(f'Simulation failure; see {simlog.name}')
        finally:
            for process in (sim,server):
                if process and process.poll() is None:
                    process.terminate()
                    try:
                        process.wait(15)
                    except subprocess.TimeoutExpired:
                        process.kill()
                        process.wait()
    records=[load(root/'episodes'/task/f'episode{ep:03d}/result.json') for ep in range(100)]
    if any(r['registration_sha256']!=sha(pin) or not r['complete'] for r in records):
        raise ValueError('Incomplete task results')
    eae_launch.atomic(root/'SUMMARY.json',dict(status='COMPLETE',successes=sum(r['success'] for r in records),episodes=100,task=task,model=args.arm))


if __name__=='__main__':
    if len(sys.argv)>1 and sys.argv[1] in ('serve','worker'):
        child(sys.argv.pop(1))
    else:
        parser=argparse.ArgumentParser()
        parser.add_argument('--arm',choices=['sup_s42','ctrl_s42'],required=True)
        parser.add_argument('--task',required=True)
        parser.add_argument('--gpu',required=True,type=int)
        parser.add_argument('--checkpoint',required=True,type=Path)
        parser.add_argument('--out',type=Path,required=True)
        evaluate(parser.parse_args())
