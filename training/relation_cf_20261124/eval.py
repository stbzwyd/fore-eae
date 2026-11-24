"""Finite relation-CF evaluations with existing official r0 workers and scenes."""
import argparse
from contextlib import ExitStack
import fcntl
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
WRIST = E/'training/supplement_20261119'
SEM = E/'eval/semantic_step_gate_20261118'
STEP = E/'eval/stepcmd_closedloop_20261117'
OUT = HERE/'evaluation'
CHECKPOINTS = E/'checkpoints/pi05_aloha_full_base'
NEW, CTRL = 'relation_s42', 'ctrl_s42'
CK = {NEW: CHECKPOINTS/'relation_cf_20261124_s42/3000',
      CTRL: CHECKPOINTS/'wrist_supplement_20261119_ctrl_s42/3000'}
TASKS = ('stack_blocks_three', 'blocks_ranking_rgb', 'pick_diverse_bottles', 'pick_dual_bottles')
STACK = TASKS[0]
R0 = 'numpy_seedsequence_42_scene_episode_call_v1'


def read(path):
    return json.loads(Path(path).read_bytes())


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(f'{path.name}.{os.getpid()}.tmp')
    temp.write_text(json.dumps(data, indent=2, allow_nan=False)+'\n')
    temp.replace(path)


def pin(path, data):
    if path.exists():
        if read(path) != data:
            raise ValueError(f'Changed evaluation registration: {path}')
    else:
        write(path, data)


def cells():
    held = read(WRIST/'EVAL_CONTRACT.json')['held8']['descriptors']
    rows = [('whole', NEW, t) for t in TASKS] + [('reorder', a, STACK) for a in (NEW, CTRL)]
    rows += [('held8', NEW, t) for t in sorted(held)]
    return {'.'.join(row): row for row in rows}


def outdir(kind, arm, task):
    if kind == 'held8':
        return OUT/kind/f'held8_{arm}_{task}_r0'
    return OUT/kind/arm/task


def finished(kind, arm, task):
    root = outdir(kind, arm, task)
    if kind == 'held8':
        p = root/'summary.json'
        if p.is_file():
            r = read(p)
            return r.get('complete') is True and r.get('expected') == r.get('episodes') == 20
        return False
    p = root/'SUMMARY.json'
    if p.is_file():
        r = read(p)
        return r.get('status') == 'COMPLETE' and r.get('episodes') == (100 if kind == 'whole' else 50)
    return False


def child(kind, role):
    job = read(os.environ['FORE_REUSE50_JOB'])
    if kind == 'whole':
        sys.path.insert(0, str(WRIST))
        import whole
        return whole.child(role)
    if role == 'serve':
        sys.path.insert(0, str(STEP))
        import common50
        historical = common50.panel
        def panel():
            p = historical()
            return dict(p, models={**p['models'], job['model']: dict(checkpoint=job['checkpoint'],
                                                                      interface='bottleneck')})
        common50.panel = panel
        import serve
        return serve.main()
    sys.path.insert(0, str(SEM))
    import suite
    suite.PANEL = dict(suite.PANEL, models={**suite.PANEL['models'], job['model']: dict(
        checkpoint=job['checkpoint'], interface='bottleneck')})
    suite.directory = lambda condition, model, task: outdir('reorder', model, task)
    import worker
    return worker.main()


def held_cell(arm, task, gpu, fds, launcher):
    src = Path(read(WRIST/'EVAL_CONTRACT.json')['held8']['descriptors'][task]['expanded_bn'])
    job = read(src)
    if (job['replicate'], job['tasks'], job['episodes'], job['service'], job['interface'], job['kind']) != (
            0, [task], list(range(20)), 'scale', 'bottleneck', 'e0'):
        raise ValueError(f'Unexpected held8 descriptor {src}')
    bind = job['expert_panel']
    if sha(bind['manifest']) != bind['manifest_sha256'] or sha(job['scene_manifest']) != job['scene_manifest_sha256']:
        raise ValueError(f'Changed held8 scenes: {task}')
    root = outdir('held8', arm, task)
    job.update(name=root.name, case=arm, checkpoint=str(CK[arm]), out=str(root))
    pin(root/'HELD8_JOB.json', job)
    env = dict(launcher.clean_environment(), SCALE_EVAL_LOCK_FDS=','.join(map(str, fds)))
    subprocess.run([str(launcher.JAX), '-Bu', str(E/'validation/scaleup_20261104/launch_eval.py'),
                    '--job', str(root/'HELD8_JOB.json'), '--gpu', str(gpu)], cwd=E, env=env,
                   pass_fds=fds, check=True)


def sim_cell(kind, arm, task, gpu, fds, launcher):
    root = outdir(kind, arm, task)
    cfg = read(WRIST/'EVAL_CONTRACT.json')['whole_task']
    if kind == 'whole':
        panel = cfg['tasks'][task]
        if sha(cfg['source_contract']) != cfg['source_contract_sha256'] or sha(panel['panel_path']) != panel['sha256']:
            raise ValueError(f'Frozen historical panel changed: {task}')
    else:
        gate = read(E/'validation/semantic_step_gate_20261118/EXPERT_ACCEPTANCE.json')
        feasible = read(E/'validation/reorder_closedloop_20261117/experts'/task/'FEASIBILITY_COMPLETE.json')
        if (gate['status'] != 'PASS' or gate['monitor_sha256'] != sha(SEM/'semantic_monitor.py')
                or not feasible['complete'] or sorted(feasible['episodes']) != list(range(50))):
            raise ValueError('Reorder experts/semantic step gate changed')
    size = 100 if kind == 'whole' else 50
    reg = dict(model=arm, interface='bottleneck', checkpoint=str(CK[arm]), step=3000,
               total_optimizer_updates=13000, task=task, episodes=list(range(size)), out=str(root),
               noise_contract=R0, replicate=0, historical_contract=cfg['source_contract'],
               historical_contract_sha256=cfg['source_contract_sha256'], comparison_scope='relation CF vs matched old-CF continuation')
    pin(root/'REGISTRATION.json', reg)
    runtime = root/'attempts'/str(time.time_ns()) if kind == 'whole' else root
    (runtime/'logs').mkdir(parents=True, exist_ok=True)
    port = 57420 + gpu
    job = dict(reg, port=port, gpu=gpu, host=socket.gethostname(), stage='all', runtime=str(runtime),
               immutable_descriptor_sha256=sha(root/'REGISTRATION.json'))
    if kind == 'reorder':
        job['condition'] = 'reorder'
    write(runtime/'JOB.json', job)
    policy = runtime/'JOB.json'
    if kind == 'reorder':
        policy = runtime/'POLICY.json'
        write(policy, dict(job, condition='taskcmd'))
    norm = CK[arm]/'assets/fore/robotwin2_clean50x50_official_pi05/norm_stats.json'
    pin(runtime/'official_registration.json', dict(checkpoint=str(CK[arm]), norm_stats_sha256=sha(norm),
                                                   step=3000, descriptor_sha256=job['immutable_descriptor_sha256']))
    pin(runtime/'official_launcher_ready.json', dict(ready=True, source_contract=cfg['source_contract_sha256']))
    env = dict(launcher.clean_environment(), FORE_REUSE50_JOB=str(policy), SEMANTIC_JOB=str(runtime/'JOB.json'))
    ready = runtime/f'server_ready_{time.time_ns()}.json'
    prog = str(Path(__file__).resolve())
    stamp = time.time_ns()
    worker_args = ['--stage','all','--shard','0','--port',str(port)] if kind == 'whole' else []
    def interrupted(*_):
        raise InterruptedError('Evaluation interrupted')
    signal.signal(signal.SIGTERM, interrupted)
    with (runtime/f'policy.{stamp}.log').open('w') as log, (runtime/f'worker.{stamp}.log').open('w') as simlog:
        server = subprocess.Popen([str(launcher.JAX), '-Bu', prog, 'child', kind, 'serve',
                  '--checkpoint', str(CK[arm]), '--port', str(port), '--ready', str(ready)], cwd=E, pass_fds=fds,
                  env=dict(env, CUDA_VISIBLE_DEVICES=str(gpu), JAX_PLATFORMS='cuda', XLA_PYTHON_CLIENT_PREALLOCATE='false'),
                  stdout=log, stderr=subprocess.STDOUT)
        sim = None
        try:
            deadline = time.monotonic() + 3600
            while not ready.is_file():
                if server.poll() is not None or time.monotonic() >= deadline:
                    raise RuntimeError(f'Policy initialization failed: {log.name}')
                time.sleep(3)
            sim = subprocess.Popen([str(launcher.SIM), '-Bu', prog, 'child', kind, 'worker', *worker_args],
                                   cwd=E, pass_fds=fds, env=launcher.sim_environment(env, gpu),
                                   stdout=simlog, stderr=subprocess.STDOUT)
            while sim.poll() is None:
                if server.poll() is not None:
                    raise RuntimeError(f'Policy server exited: {log.name}')
                time.sleep(3)
            if sim.returncode:
                raise RuntimeError(f'Simulation failed: {simlog.name}')
        finally:
            for process in (sim, server):
                if process and process.poll() is None:
                    process.terminate()
                    try:
                        process.wait(20)
                    except subprocess.TimeoutExpired:
                        process.kill()
                        process.wait()
    rows = [read(root/'episodes'/task/f'episode{i:03}/result.json') for i in range(size)]
    if not all(r['complete'] and r['checkpoint'] == str(CK[arm]) and r['replicate'] == 0
               and r['episode'] == i and r['registration_sha256'] == (
                   job['immutable_descriptor_sha256'] if kind == 'whole' else sha(runtime/'official_registration.json'))
               for i, r in enumerate(rows)):
        raise ValueError(f'Incomplete or mismatched episodes in {root}')
    write(root/'SUMMARY.json', dict(status='COMPLETE', episodes=size, model=arm, task=task,
                                   successes=sum(r['success'] for r in rows)))


def run(cell, gpu):
    kind, arm, task = cell
    if finished(*cell):
        return
    receipt = read(HERE/'runs/relation_s42/FINISHED.json')
    if receipt['status'] != 'PASS' or Path(receipt['checkpoint']) != CK[NEW]:
        raise ValueError('Missing completed relation training')
    if not (CK[arm]/'params/_METADATA').is_file():
        raise FileNotFoundError(CK[arm])
    sys.path.insert(0, str(E/'eval/gpu_pool_20261104'))
    import common
    sys.path.insert(0, str(E/'eval'))
    import eae_launch
    with ExitStack() as stack:
        root = outdir(kind, arm, task)
        root.mkdir(parents=True, exist_ok=True)
        cell_lock = stack.enter_context((root/'cell.lock').open('a'))
        fcntl.flock(cell_lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        inherited = os.environ.get('CRAFT_LOCK_FDS') or os.environ.get('SCALE_EVAL_LOCK_FDS', '')
        fds = tuple(int(s) for s in inherited.split(',') if s)
        if not fds:
            lock = common.root()/'host_gpu_locks'/socket.gethostname()/f'gpu{gpu}.lock'
            lock.parent.mkdir(parents=True, exist_ok=True)
            handle = stack.enter_context(lock.open('a'))
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
            fds = (handle.fileno(),)
        for fd in fds:
            os.fstat(fd)
        if gpu not in common.gpu_snapshot()['idle_gpu_indices']:
            raise BlockingIOError(f'GPU {gpu} is occupied')
        if kind == 'held8':
            held_cell(arm, task, gpu, fds, eae_launch)
        else:
            sim_cell(kind, arm, task, gpu, fds, eae_launch)
        if not finished(*cell):
            raise RuntimeError(f'Cell did not publish completion: {cell}')


def main():
    if sys.argv[1:2] == ['child']:
        _, kind, role = sys.argv[1:4]
        del sys.argv[1:4]
        return child(kind, role)
    parser = argparse.ArgumentParser(description=__doc__)
    p = parser.add_subparsers(dest='cmd', required=True)
    p.add_parser('list')
    p.add_parser('status')
    p.add_parser('report')
    r = p.add_parser('run')
    r.add_argument('job', choices=cells())
    r.add_argument('--gpu', type=int, choices=range(8), required=True)
    args = parser.parse_args()
    jobs = cells()
    if args.cmd == 'run':
        return run(jobs[args.job], args.gpu)
    if args.cmd == 'list':
        data = list(jobs)
    else:
        done = [name for name, cell in jobs.items() if finished(*cell)]
        data = dict(status='COMPLETE' if len(done) == len(jobs) else 'WAIT',
                    completed_jobs=done, pending_jobs=[j for j in jobs if j not in done])
        if args.cmd == 'report' and data['status'] == 'COMPLETE':
            from eval_score import score
            data = score()
            write(OUT/'RESULTS.json', data)
    print(json.dumps(data, indent=2, allow_nan=False))


if __name__ == '__main__':
    main()
