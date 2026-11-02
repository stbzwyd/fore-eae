#!/usr/bin/env python3
"""Finish the isolated CPU comparison when checkpoint4000 is committed."""
import datetime
import json
from pathlib import Path
import subprocess
import sys
import time

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
CHECKPOINT = ROOT / 'checkpoints/pi05_aloha_full_base/craft_20261101_obj14_full_s42/4000'
BEFORE = HERE / 's1_cpu16/result.json'
AFTER = HERE / 'full4000_cpu16'
STATUS = HERE / 'PAIR_STATUS.json'


def status(phase, **extra):
    record = dict(phase=phase, utc=datetime.datetime.now(datetime.timezone.utc).isoformat(), **extra)
    temporary = STATUS.with_suffix('.tmp')
    temporary.write_text(json.dumps(record, indent=2) + '\n')
    temporary.replace(STATUS)
    print(json.dumps(record), flush=True)


def main():
    while True:
        ready = all(p.is_file() for p in (CHECKPOINT / '_CHECKPOINT_METADATA', CHECKPOINT / 'params/_METADATA'))
        if ready and BEFORE.is_file():
            break
        status('WAITING', s1_ready=BEFORE.is_file(), checkpoint4000_ready=ready)
        time.sleep(30)
    command = [sys.executable, str(HERE / 'probe.py'), 'run', '--checkpoint', str(CHECKPOINT),
               '--output-dir', str(AFTER), '--backend', 'cpu', '--cpu-threads', '16',
               '--max-samples', '16', '--noise-repeats', '1']
    status('RUNNING_FULL4000', command=command)
    with (HERE / 'full4000_cpu16.stdout.log').open('x') as stream:
        result = subprocess.run(command, stdout=stream, stderr=subprocess.STDOUT)
    if result.returncode:
        status('FAILED_FULL4000', returncode=result.returncode)
        return result.returncode
    command = [sys.executable, str(HERE / 'probe.py'), 'compare', '--before', str(BEFORE),
               '--after', str(AFTER / 'result.json'), '--output', str(HERE / 'COMPARISON.json')]
    result = subprocess.run(command)
    status('COMPLETE' if result.returncode == 0 else 'FAILED_COMPARE', returncode=result.returncode)
    return result.returncode


if __name__ == '__main__':
    raise SystemExit(main())
