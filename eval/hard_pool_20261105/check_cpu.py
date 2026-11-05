"""Parallel S admission and matched hard host binding; no GPU or network."""
import importlib.util
import json
from pathlib import Path
import sys
import tempfile

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT/'training/small_pilots_20261105'))
import h20_queue as pilots
spec = importlib.util.spec_from_file_location('hard_pool_queue_fixture', HERE/'hard_queue.py')
hard = importlib.util.module_from_spec(spec); spec.loader.exec_module(hard)
with tempfile.TemporaryDirectory() as directory:
    pilots.WORK = Path(directory)
    pilots.q.atomic(pilots.WORK/'arms/p/TERMINAL.json', dict(status='COMPLETE'))
    assert pilots.ARMS.index('s') < pilots.ARMS.index('moda')
    assert pilots.eligible('c') and pilots.eligible('s')  # C need not be terminal.
    assert not pilots.eligible('moda')
    pilots.q.atomic(pilots.WORK/'arms/s/jobs/smoke50/STARTED.json', dict(example=True))
    pilots.q.atomic(pilots.WORK/'arms/s/OWNER.json', dict(host='h20-2'))
    assert pilots.eligible('moda')  # S admitted; independent ModA may run.
    pilots.q.atomic(pilots.WORK/'arms/s/jobs/smoke50/EXIT.json', dict(returncode=0))
    assert not pilots.eligible('moda')  # A stale STARTED alone is insufficient.
    pilots.q.atomic(pilots.WORK/'arms/s/TERMINAL.json', dict(status='COMPLETE'))
    assert pilots.eligible('moda')
assert hard.group_available({}, 'h20-2')
assert hard.group_available(dict(host='h20-2'), 'h20-2')
assert not hard.group_available(dict(host='h20-2'), 'h20-4')
for path in HERE.glob('*.py'):
    compile(path.read_text(), str(path), 'exec')
print(json.dumps(dict(status='PASS', S_parallel_with_C=True, S_before_ModA=True,
                     stale_S_receipt_does_not_admit_ModA=True, hard_task_host_binding=True,
                     gpu_jobs_started=0)))
