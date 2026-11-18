"""Finite A100-2 suite. An expert failure switches to report-only while old cells drain."""
import fcntl
import importlib.util
import os
import socket
import subprocess
import sys
import time
import traceback

from suite import HERE, E, OUT, REORDER, BLOCKS, MODELS, cells, mandatory_cells, directory, atomic, now, read
sys.path.insert(0,str(E/'eval'))
import eae_launch

def gpu_pool():
    spec = importlib.util.spec_from_file_location('semantic_gpu_leases',E/'eval/coverage_20261109/controller.py')
    pool = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(pool)
    return pool

def legacy_done():
    for task in BLOCKS:
        for model in MODELS:
            root = REORDER/'runs_contact_v2'/model/task
            if not read(root/'COMPLETE.json').get('complete'):
                return False
            if len(list((root/'stepcmd'/'episodes'/task).glob('episode*/result.json'))) != 50:
                return False
    return True

def refresh():
    subprocess.run([sys.executable,'-B',str(HERE/'report.py')],check=True,cwd=E)

def offline_final():
    guard = OUT/'OFFLINE_FINAL.json'
    if guard.exists():
        return
    subprocess.run([str(eae_launch.SIM),'-B',str(HERE/'offline_compare.py')],check=True,cwd=E)
    receipt = read(OUT/'OFFLINE_REPORT.json')
    assert receipt.get('status') == 'SNAPSHOT_COMPLETE'
    assert receipt.get('available') == {'stepcmd500':500, 'reorder_contact_v2':300}, receipt.get('available')
    atomic(guard,dict(utc=now(),original_stepcmd=500,legacy_reorder=300,report=str(OUT/'OFFLINE_REPORT.json')))

def run_stage(ordered_cells, pool, *, spare_only=False):
    pending = [cell for cell in ordered_cells if not read(directory(*cell)/'COMPLETE.json').get('complete')]
    live = {}
    errors = []
    reported = 0
    while pending or live:
        for cell,(proc,fds,log) in list(live.items()):
            code = proc.poll()
            if code is None:
                continue
            if code or not read(directory(*cell)/'COMPLETE.json').get('complete'):
                errors.append(dict(cell=cell,exit_code=code,log=log.name))
            log.close()
            for fd in fds:
                fd.close()
            del live[cell]
        if errors:
            pending.clear()
        pending = [cell for cell in pending if not read(directory(*cell)/'COMPLETE.json').get('complete')]
        for gpu in pool.c.gpu_snapshot()['idle_gpu_indices'] if pending else []:
            try:
                fds = pool.gpu_locks(gpu)
            except BlockingIOError:
                continue
            for cell in list(pending):
                root = directory(*cell)
                root.mkdir(parents=True,exist_ok=True)
                lock = (root/'cell.lock').open('a')
                try:
                    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
                    fds.append(lock)
                    break
                except BlockingIOError:
                    lock.close()
            else:
                for fd in fds:
                    fd.close()
                break
            pending.remove(cell)
            log = (root/f'launcher.{time.time_ns()}.log').open('w')
            nums = tuple(fd.fileno() for fd in fds)
            try:
                proc = subprocess.Popen([sys.executable,'-Bu',str(HERE/'run_cell.py'),*cell,str(gpu)],
                          cwd=E,env=dict(os.environ,CRAFT_LOCK_FDS=','.join(map(str,nums))),
                          pass_fds=nums,stdout=log,stderr=subprocess.STDOUT,stdin=subprocess.DEVNULL)
            except BaseException:
                for fd in fds:
                    fd.close()
                log.close()
                raise
            live[cell] = (proc,fds,log)
            atomic(root/'STARTED.json',dict(utc=now(),cell=cell,pid=proc.pid,gpu=gpu,host=socket.gethostname()))
            if not pending:
                break
        if spare_only and pending and not live:
            atomic(OUT/'OPTIONAL_TASKCMD_DEFERRED.json',dict(utc=now(),cells=pending,
                   reason='No available lease for optional top-ups; retain paired taskcmd references.'))
            break
        stages = list(dict.fromkeys(cell[0] for cell in (*live, *pending)))
        atomic(OUT/'STATUS.json',dict(utc=now(),status='RUNNING' if not errors else 'DRAINING_AFTER_ERROR',
               stage=stages[0] if stages else 'stage_complete',running={'/'.join(c):v[0].pid for c,v in live.items()},pending=pending,errors=errors))
        if time.monotonic()-reported >= 240:
            refresh()
            reported = time.monotonic()
        if legacy_done():
            offline_final()
        if live or pending:
            time.sleep(20)
    if errors:
        raise RuntimeError(str(errors))
    refresh()

def run():
    assert socket.gethostname()=='deepx-a100-40g-2'
    reported = 0
    while True:
        expert = read(OUT/'EXPERT_ACCEPTANCE.json')
        gate = expert.get('status','PENDING')
        if gate in ('FAIL','ERROR','PASS') and not (OUT/'GATE_RECORDED.json').exists():
            from record_acceptance import record
            record()
            atomic(OUT/'GATE_RECORDED.json',dict(utc=now(),verdict=gate))
        drained = legacy_done()
        status = ('STOPPED_EXPERT_ACCEPTANCE' if gate in ('FAIL','ERROR') else
                  'WAIT_EXPERT' if gate != 'PASS' else 'WAIT_LEGACY')
        atomic(OUT/'STATUS.json',dict(utc=now(),status=status,expert=gate,old_six_complete=drained,
                                     controller_pid=os.getpid(),new_model_jobs_started=0))
        if time.monotonic()-reported >= 240 or not (OUT/'REPORT.json').exists():
            refresh()
            reported = time.monotonic()
        if drained:
            offline_final()
            if gate in ('FAIL','ERROR'):
                refresh()
                return
        # Current legacy workers keep their leases. A passed expert gate allows any
        # already idle GPU to start the registered new work while those cells drain.
        offline = read(OUT/'OFFLINE_REPORT.json')
        if gate=='PASS' and offline.get('status')=='SNAPSHOT_COMPLETE' and offline['available'].get('stepcmd500')==500:
            break
        time.sleep(25)
    pool = gpu_pool()
    run_stage(mandatory_cells(), pool)
    run_stage(cells('taskcmd'), pool, spare_only=True)
    while not legacy_done():
        refresh()
        time.sleep(120)
    offline_final()
    atomic(OUT/'STATUS.json',dict(utc=now(),status='COMPLETE'))
    refresh()

def main():
    OUT.mkdir(parents=True,exist_ok=True)
    with (OUT/'controller.lock').open('a') as lock:
        try:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:
            return
        try:
            run()
        except Exception:
            atomic(OUT/'STATUS.json',dict(utc=now(),status='STOPPED_IMPLEMENTATION_ERROR',error=traceback.format_exc()))
            raise

if __name__=='__main__':
    main()
