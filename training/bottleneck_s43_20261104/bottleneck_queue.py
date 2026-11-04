"""Prepared standalone A100 continuation; never edits/restarts the AUX queue."""
import argparse
import fcntl
import importlib.util
import json
import os
from pathlib import Path
import socket
import subprocess
import time
import traceback

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
AUX = ROOT/'training/craft_20261102_gpu_recovery/runtime'
spec = importlib.util.spec_from_file_location('bottleneck43_queue_helpers',
    ROOT/'training/craft_20261031/craft_queue.py')
q = importlib.util.module_from_spec(spec)
spec.loader.exec_module(q)
q.HERE = HERE
q.RUNTIME = HERE/'runtime'
q.NAMES = dict(s1='craft_20261104_obj14_s1_s43', control='craft_20261104_obj14_fmonly_s43')


def read(path):
    return json.loads(path.read_text()) if path.exists() else {}


def progress(message):
    # Keep preparation/queue logging independent; root decides when to append
    # the concise status to G4. No frozen source or shared research log edits.
    q.RUNTIME.mkdir(parents=True, exist_ok=True)
    with (q.RUNTIME/'EVENTS.jsonl').open('a') as f:
        f.write(json.dumps(dict(utc=q.utc(), message=message), ensure_ascii=False)+'\n')


q.progress = progress


def checkpoint_events():
    cp = ROOT/'checkpoints/pi05_aloha_full_base'/q.NAMES['control']/'4000'
    target = q.RUNTIME/'eval_requests/control4000.json'
    if target.exists() or not all((cp/p).exists() for p in ['_CHECKPOINT_METADATA','params/_METADATA']):
        return
    q.atomic(target, dict(status='READY_FOR_A100_DEV', utc=q.utc(), checkpoint=str(cp),
        experiment=q.NAMES['control'], protocol='E0 dev rep0/rep1 then screen2 E1',
        baselines=['motiona100_20261027_v2_push_s42', 'craft_20261101_obj14_fmonly_s42/4000'],
        comparison='same machine and batch; all results retained'))


q.checkpoint_events = checkpoint_events


def finish(label, receipt):
    directory = q.RUNTIME/'jobs'/label
    expected = {'smoke20':20, 's1':1000, 'control':4000}[label]
    step = read(directory/'STEP.json')
    ok = (receipt.get('exit_code') == 0 and step.get('step') == expected
          and step.get('finite') is True and not list(directory.glob('NONFINITE*.json')))
    result = dict(receipt, status='COMPLETE' if ok else 'FAILED',
                  expected_steps=expected, durable_step=step.get('step'), finite=step.get('finite'))
    q.atomic(directory/'TERMINAL.json', result)
    return result


def adopt_existing():
    for directory in sorted((q.RUNTIME/'jobs').glob('*')):
        if (directory/'TERMINAL.json').exists() or not (directory/'STARTED.json').exists():
            continue
        receipt = read(directory/'STARTED.json')
        while q.alive(receipt['owner']):
            q.state('ADOPTING_'+directory.name, child=receipt['owner'])
            checkpoint_events()
            time.sleep(20)
        exit_record = read(directory/'EXIT.json')
        if 'returncode' not in exit_record:
            raise RuntimeError('Interrupted trainer has no durable exit: '+str(directory))
        finish(directory.name, dict(receipt, exit_code=exit_record['returncode'],
                                   adopted=True))


def aux_done():
    terminal = read(AUX/'jobs/aux03_gpu1/TERMINAL.json')
    current = read(AUX/'CURRENT.json')
    supervisor = read(AUX/'SUPERVISOR.json')
    live = [record[k] for record in [current, supervisor] for k in ['owner','child']
            if record.get(k) and q.alive(record[k])]
    # A failed AUX job can finish its queue too; never restart it here.
    return (terminal.get('status') in ['COMPLETE','FAILED']
            and current.get('phase') == 'TRAINING_COMPLETE' and not live)


def run():
    if socket.gethostname() != 'deepx-a100-40g-3':
        raise RuntimeError('This independent queue is prepared for A100-3 only')
    if read(HERE/'RECIPE_DIFF.json').get('status') != 'PASS':
        raise RuntimeError('CPU recipe comparison has not passed')
    q.RUNTIME.mkdir(parents=True, exist_ok=True)
    with (q.RUNTIME/'queue.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX|fcntl.LOCK_NB)
        adopt_existing()
        while not aux_done():
            q.state('WAIT_AUX_QUEUE_EXIT', dependency=str(AUX))
            time.sleep(20)
        # The old queue disables drain at its own exit. Re-enable only after
        # it has completely exited; wait for any already-started evals.
        q.drain(started=False, enabled=True)
        handles = None
        try:
            while handles is None:
                handles = q.acquire(list(range(8)))
                if handles is None:
                    q.state('WAIT_ALL_GPU')
                    time.sleep(20)
            q.drain(started=True, enabled=True)
            sequence = [('smoke20',['--stage','s1','--smoke','20']),
                        ('s1',['--stage','s1']), ('control',['--stage','control'])]
            for label, args in sequence:
                os.environ['CRAFT_PROGRESS_PATH'] = str(q.RUNTIME/'jobs'/label/'STEP.json')
                result = finish(label, q.run_child(label, args, list(range(8)), handles))
                if result['status'] != 'COMPLETE':
                    raise RuntimeError(label+' did not complete; retained all receipts')
                checkpoint_events()
            q.state('TRAINING_COMPLETE')
            progress('Independent seed43 S1+control4000 complete; dev request saved.')
        finally:
            if handles:
                for handle in handles:
                    handle.close()
            q.drain(started=False, enabled=False)


def supervise():
    q.RUNTIME.mkdir(parents=True, exist_ok=True)
    with (q.RUNTIME/'supervisor.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX|fcntl.LOCK_NB)
        for attempt in range(4):
            if read(q.RUNTIME/'CURRENT.json').get('phase') in ['TRAINING_COMPLETE','NEEDS_ATTENTION']:
                return
            with (q.RUNTIME/f'controller_{time.time_ns()}.log').open('x') as log:
                proc = subprocess.Popen(['/usr/bin/python3','-u','-B',str(HERE/'bottleneck_queue.py'),'--run'],
                    stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT)
                while proc.poll() is None:
                    q.atomic(q.RUNTIME/'SUPERVISOR.json', dict(status='RUNNING', utc=q.utc(),
                        owner=q.identity(os.getpid()), child=q.identity(proc.pid), attempt=attempt))
                    time.sleep(20)
                if proc.returncode == 0:
                    q.atomic(q.RUNTIME/'SUPERVISOR.json', dict(status='COMPLETE', utc=q.utc()))
                    return
        q.state('NEEDS_ATTENTION', error='Controller exit retry limit reached; no trainer killed')


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    g = p.add_mutually_exclusive_group()
    g.add_argument('--run', action='store_true')
    g.add_argument('--supervise', action='store_true')
    args = p.parse_args()
    if args.supervise:
        supervise()
    elif args.run:
        try:
            run()
        except Exception:
            q.state('NEEDS_ATTENTION', error=traceback.format_exc())
            progress('Queue stopped; failure saved to CURRENT.json, AUX untouched.')
            raise
    else:
        print('PREPARED ONLY: AUX exit -> acquire8 idle GPUs -> S1 smoke20 -> S1_1000 -> control4000 (LR9000)')
