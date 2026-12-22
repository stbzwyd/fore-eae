"""NEW launch whitelist compatibility and finite CPU report reconciliation."""
import hashlib
import importlib.util
import inspect
import os
from pathlib import Path
import subprocess
import sys
import textwrap
import time

FILE = Path(__file__).resolve()
spec = importlib.util.spec_from_file_location('finite_followup_r1', FILE.with_name('followup_h20_queue_20261027.py'))
entry = importlib.util.module_from_spec(spec); spec.loader.exec_module(entry)
entry.FILE = FILE
entry.base.__file__ = str(FILE)
pool = entry.pool
original_command = entry.base.build_command
original_report = entry.report_ready_pairs
original_base = entry.FinitePool.__bases__[0]


def build_command(job, assigned, attempt):
    command, env, output = original_command(job, assigned, attempt)
    assert command[1].endswith('/explore_eval_launch_20261027.py')
    command[1] = str(FILE.with_name('followup_eval_launch_r2_20261027.py'))
    return command, env, output


def report_ready_pairs():
    original_report()
    for path in (entry.HERE / 'reports').glob('*.json'):
        state = pool.read(path, {})
        if state.get('status') not in ('INTENT', 'RUNNING', 'RETRY_WAIT'):
            continue
        child = state.get('child')
        current = pool.identity(child['pid']) if child else None
        alive = bool(current and current['state'] not in ('Z', 'X') and
                     all(current[k] == child[k] for k in ('pid', 'start_ticks', 'uid', 'argv')))
        if alive:
            continue
        history = path.parent / 'history' / (path.stem + '.' + str(time.time_ns()) + '.json')
        pool.atomic(history, state)
        output = Path(state.get('output', entry.ROOT / 'eval/results/six_panel_20261027' / (state['label'] + '.json')))
        if output.exists():
            report = pool.read(output, {})
            if report.get('status') in ('COMPLETE', 'PARTIAL') and 'e0' in report and 'whole_task' in report:
                pool.atomic(path, dict(state, status='COMPLETE', report_status=report['status'],
                    completed_utc=pool.now(), output=str(output), output_sha256=pool.sha(output),
                    original_intent_archive=str(history)))
                continue
        log = Path(state.get('log', path.with_suffix('.log')))
        error = log.read_text(errors='replace')[-4000:] if log.exists() else 'No CPU report log/output after child exit'
        retry = int(state.get('retries', 0))
        # Retry only clear environment startup failures or an orphaned pre-Popen intent.
        environment = state.get('status') == 'INTENT' or any(t in error for t in
            ('ModuleNotFoundError', 'Connection reset', 'Temporary failure', 'Resource temporarily unavailable', 'Input/output error'))
        if not environment or retry >= 3:
            pool.atomic(path, dict(state, status='FAILED_REVIEW', error=error, completed_utc=pool.now(),
                                  original_intent_archive=str(history)))
            continue
        retry += 1
        command = list(state['command']); label = state['label'] + '_retry' + str(retry)
        command[command.index('--label') + 1] = label
        log = path.with_suffix('.retry' + str(retry) + '.log')
        with log.open('x') as f:
            process = subprocess.Popen(command, stdin=subprocess.DEVNULL, stdout=f, stderr=subprocess.STDOUT,
                cwd=entry.ROOT / 'eval', env=dict(os.environ, CUDA_VISIBLE_DEVICES='', JAX_PLATFORMS='cpu'), start_new_session=True)
        pool.atomic(path, dict(state, status='RUNNING', retries=retry, label=label, command=command,
            child=pool.identity(process.pid), log=str(log), retry_utc=pool.now(), original_intent_archive=str(history),
            output=str(entry.ROOT / 'eval/results/six_panel_20261027' / (label + '.json'))))


def reports_finished():
    return all(pool.read(p, {}).get('status') not in ('INTENT', 'RUNNING', 'RETRY_WAIT')
               for p in (entry.HERE / 'reports').glob('*.json'))


entry.base.build_command = build_command
entry.report_ready_pairs = report_ready_pairs
entry.original_base = original_base
entry.reports_finished = reports_finished
# Preserve the validated six-job lifecycle, waiting for already spawned CPU reports.
source = textwrap.dedent(inspect.getsource(entry.FinitePool.tick))
source = source.replace('super().tick()', 'original_base.tick(self)')
needle = "if jobs and all(self.state(j['name']).get('status') in pool.FINISHED for j in jobs):"
assert source.count(needle) == 1
source = source.replace(needle, needle[:-1] + ' and reports_finished():')
exec(compile(source, '<finite_followup_tick_with_report_reaper>', 'exec'), entry.__dict__)
entry.FinitePool.tick = entry.tick

if __name__ == '__main__':
    raise SystemExit(entry.main())
