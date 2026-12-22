"""One finite keeper for the authorized 120-candidate private press batch."""
import fcntl
import json
import os
from pathlib import Path
import subprocess
import sys
import time

HERE = Path(__file__).resolve().parent
RUN = HERE / 'generation_v1/collection_press_raise_contactpoint_20261027_v1'
# Retire only our previous private-data collector at a normal pair boundary.
pilot = json.loads((HERE / 'generation_v1/pilot_v6_contactpoint_20261027/PILOT_DONE.json').read_text())
assert pilot['status'] == 'PASS' and pilot['pilot_only'] is True
OLD = HERE / 'generation_v1/collection_press_raise_20261027_v1'
(OLD / 'STOP_AFTER_PAIR').touch(exist_ok=True)
started_wait = time.time()
while True:
    try:
        old = json.loads((OLD / 'keeper_heartbeat.json').read_text())
        pid = int(old['child_pid'])
        command = (Path('/proc') / str(pid) / 'cmdline').read_bytes().decode(errors='replace')
        running = str(HERE / 'collector_r2.py') in command
    except (OSError, ValueError, KeyError):
        running = False
    if not running:
        break
    if time.time() - started_wait > 1200:
        raise RuntimeError('Previous private collector did not retire normally; no new GPU work started')
    time.sleep(5)
source_plan = json.loads((HERE / 'fallback_press_raise_v1/plan.json').read_text())
previous = json.loads((OLD / 'completed.json').read_text()) if (OLD / 'completed.json').exists() else {'pairs': []}
done_ids = {x['pair_id'] for x in previous['pairs']}
retirement = HERE / 'CONTACTPOINT_PRIOR_RETIREMENT_20261027.json'
if not retirement.exists():
    retirement.write_text(json.dumps(dict(status='RETIRED_AT_PAIR_BOUNDARY', direction='press->raise',
        reason='Official contact-point reference implementation fix after independent passing pilot; retain old actor-origin precondition failures',
        completed=previous['pairs'], unexecuted_pair_ids=[c['pair_id'] for c in source_plan['candidates'] if c['pair_id'] not in done_ids],
        previous_run=str(OLD), training_positive_pairs=sum(x.get('pair_valid', False) for x in previous['pairs'])), indent=2))
RUN.mkdir(parents=True, exist_ok=True)
with (RUN / 'keeper.lock').open('a+') as lock:
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    failures = 0
    deadline = time.time() + 13 * 3600
    while not (RUN / 'PRESS_EXPORT_READY.json').exists():
        if (RUN / 'BATCH_READY_FOR_TRANSFER.json').exists():
            exporter = HERE / 'make_press_export_r3.py'
            if exporter.exists():
                with (RUN / 'export.log').open('a') as log:
                    result = subprocess.run([sys.executable, str(exporter), '--run', str(RUN)], stdout=log, stderr=subprocess.STDOUT)
                if result.returncode == 0 and (RUN / 'PRESS_EXPORT_READY.json').exists():
                    break
                failures += 1
            elif time.time() < deadline:
                temp = RUN / 'keeper_heartbeat.tmp'
                temp.write_text(json.dumps(dict(pid=os.getpid(), status='WAIT_EXPORT_HELPER', heartbeat_epoch=time.time(), restarts=failures)))
                os.replace(temp, RUN / 'keeper_heartbeat.json')
                time.sleep(30)
                continue
            else:
                failures = 3
            if failures >= 3:
                (RUN / 'GENERATION_FAILED.json').write_text(json.dumps(dict(status='EXPORT_FAILURE_EXHAUSTED', training_ready=False)))
                break
            time.sleep(30)
            continue
        argv = [sys.executable, '-u', str(HERE / 'collector_r3.py'), '--plan', str(HERE / 'fallback_press_raise_v1/plan.json'), '--out', str(RUN)]
        with (RUN / 'collector.log').open('a') as log:
            child = subprocess.Popen(argv, stdout=log, stderr=subprocess.STDOUT)
            while child.poll() is None:
                temp = RUN / 'keeper_heartbeat.tmp'
                temp.write_text(json.dumps(dict(pid=os.getpid(), child_pid=child.pid, heartbeat_epoch=time.time(), restarts=failures)))
                os.replace(temp, RUN / 'keeper_heartbeat.json')
                time.sleep(10)
        if (RUN / 'BATCH_READY_FOR_TRANSFER.json').exists():
            continue
        failures += 1
        if failures >= 3:
            (RUN / 'GENERATION_FAILED.json').write_text(json.dumps(dict(status='TECHNICAL_FAILURE_EXHAUSTED', restarts=failures,
                returncode=child.returncode, training_ready=False, reason='Three collector failures; retained logs/attempts are not scientific negative results'), indent=2))
            break
        time.sleep(30)
