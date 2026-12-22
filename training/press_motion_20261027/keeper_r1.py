"""One finite keeper for the authorized 120-candidate private press batch."""
import fcntl
import json
import os
from pathlib import Path
import subprocess
import sys
import time

HERE = Path(__file__).resolve().parent
RUN = HERE / 'generation_v1/collection_raise_press_20261027_v1'
RUN.mkdir(parents=True, exist_ok=True)
with (RUN / 'keeper.lock').open('a+') as lock:
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    failures = 0
    deadline = time.time() + 13 * 3600
    while not (RUN / 'PRESS_EXPORT_READY.json').exists():
        if (RUN / 'BATCH_READY_FOR_TRANSFER.json').exists():
            exporter = HERE / 'make_press_export.py'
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
        argv = [sys.executable, '-u', str(HERE / 'collector_r1.py'), '--plan', str(HERE / 'generation_v1/plan.json'), '--out', str(RUN)]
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
