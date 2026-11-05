"""Finish the seven already-started A100 evaluations, never allocate a GPU."""
import datetime as dt
import fcntl
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import time

HERE = Path(__file__).resolve().parent
E = HERE.parents[1]
Q = E/'eval/a100_eval_20261030'
sys.path.insert(0, str(E/'eval'))
import results_ledger_20261030 as ledger
spec = importlib.util.spec_from_file_location('old_line_native', Q/'controller_r4.py')
native = importlib.util.module_from_spec(spec)
spec.loader.exec_module(native)
TARGETS = [
    'a100r2add_20261031_e1_fm42cfg15_screen2',
    'ainterp_20261031_e0_fm42_r0', 'ainterp_20261031_e1_fm42_r0',
    'ainterp_20261031_e0_fm43_r0', 'ainterp_20261031_e0_i1e4w01_r0',
    'ainterp_20261031_e1_i1e4w01_r0', 'ainterp_20261031_e0_i2press43_r0',
]


def now():
    return dt.datetime.now(dt.timezone.utc).isoformat()


def record(name, rec):
    path = HERE/'finished'/f'{name}.json'
    if path.exists():
        return
    attempt = Path(rec['attempt_dir'])
    job = native.read(attempt/'job.json')
    summary = native.read(Path(job['out'])/'summary.json')
    proof = dict(status='OLD_LINE_FINISHED_20261105', utc=now(), name=name,
                 native_status=rec['status'], job=job, summary=summary,
                 attempt=str(attempt), new_attempts_cancelled=True)
    native.atomic(path, proof)
    ledger.append([dict(evaluation_id=name+'/old_line_finished', name=name,
        status='OLD_LINE_FINISHED_20261105', seed=job.get('training_seed', 'unknown'),
        eval_machine='A100-3', eval_batch=job.get('batch_id', 'old_line'),
        eval_set_n=f"completed {summary.get('episodes', '?')}/{summary.get('expected', '?')}",
        whole='See native result; E0 summary successes are not new-command following',
        verdict='Old line retired; native terminal status='+rec['status']+
                '; preserve all results, no further retries or follow-ups.',
        observed_utc=proof['utc'], sources=[str(path)])])
    with (E/'docs/G4_PROGRESS.md').open('a') as stream:
        fcntl.flock(stream, fcntl.LOCK_EX)
        stream.write(f"\n\n- {now()} OLD_LINE_FINISHED_20261105: `{name}`, "
                     f"native={rec['status']}; result retained; no further old-line work.\n")


def run():
    with (HERE/'watch.lock').open('a') as guard:
        fcntl.flock(guard, fcntl.LOCK_EX | fcntl.LOCK_NB)
        start = time.monotonic()
        restarts = 0
        while time.monotonic()-start < 24*3600:
            policy = native.scheduler_policy()
            if not policy.get('retired_old_line'):
                raise RuntimeError('Old-line retirement policy missing; no restart allowed')
            state = native.read(Q/'runtime/state.json')
            pending = []
            for name in TARGETS:
                rec = state.get('jobs', {}).get(name, {})
                if rec.get('status') in {'COMPLETE', 'FAILED', 'RETRY_PENDING'}:
                    record(name, rec)
                else:
                    pending.append(name)
            native.atomic(HERE/'STATE.json', dict(utc=now(), pid=os.getpid(),
                status='WAIT_EXISTING_JOBS' if pending else 'COMPLETE', pending=pending,
                finished=len(TARGETS)-len(pending), cpu_restarts=restarts, gpu_started=False))
            if not pending:
                return
            controllers = []
            for p in Path('/proc').glob('[0-9]*'):
                who = native.ident(int(p.name))
                if who and who['uid'] == os.getuid() and who['state'] != 'Z' and \
                        str(Q/'controller_r4.py') in who['argv'] and '--run' in who['argv']:
                    controllers.append(who)
            if not controllers and restarts < 3:
                restarts += 1
                with (HERE/f'controller_recovery_{time.time_ns()}.log').open('x') as log:
                    subprocess.Popen(['/usr/bin/python3', '-B', '-u',
                        str(Q/'controller_r4.py'), '--run'], cwd=E,
                        stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
                        start_new_session=True)
            time.sleep(30)
        native.atomic(HERE/'TIMEOUT.json', dict(status='TIMEOUT', utc=now(),
            existing_workers_untouched=True))


if __name__ == '__main__':
    run()
