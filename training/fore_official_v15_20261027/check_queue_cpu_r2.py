"""No-GPU lifecycle contracts for the NEW finite controller."""
import hashlib
import json
from pathlib import Path
import shutil
import tempfile
from unittest.mock import patch

import full_queue_r2 as queue


def main():
    plan = queue.build_plan()
    assert [(x['phase'], x['smoke']) for x in plan['jobs']] == [
        ('FM', True), ('FM', False), ('FS', True), ('AUX', False), ('FS', False)]
    target = queue.HERE/'validation'
    with tempfile.TemporaryDirectory(prefix='queue_r2_cpu_', dir=target) as folder:
        root = Path(folder)
        with patch.object(queue, 'WORK', root), patch.object(queue, 'SHARED', root/'locks'):
            q = queue.Queue(dict(plan=plan))
            for job in plan['jobs']:
                name, args = q.argv(job, 0)
                retry, retry_args = q.argv(job, 1)
                assert name != retry and retry.endswith('_retry1')
                assert '--resume' not in args and '--overwrite' not in args
                assert args[args.index('--phase')+1] == job['phase']
                assert ('--smoke-steps' in args) == job['smoke']
            rows = '\n'.join(f'{i}, GPU-{i}, NVIDIA H20, 0' for i in range(4))
            def gpu6_only(args, **kwargs):
                return rows if '--query-gpu=index,uuid,name,memory.used' in args else '777, GPU-6\n'
            space = shutil._ntuple_diskusage(4*1024**4, 1024**4, 3*1024**4)
            with patch.object(queue.shutil, 'disk_usage', return_value=space), patch.object(queue.subprocess, 'check_output', side_effect=gpu6_only):
                assert q.reserve(), 'Other user on GPU6 must not block idle selected GPUs'
                q.unlock()
            def selected_busy(args, **kwargs):
                return rows if '--query-gpu=index,uuid,name,memory.used' in args else '777, GPU-6\n888, GPU-2\n'
            with patch.object(queue.shutil, 'disk_usage', return_value=space), patch.object(queue.subprocess, 'check_output', side_effect=selected_busy):
                assert not q.reserve(), 'Selected GPU compute process must prevent launch'
                assert not q.locks
            log = root/'train.log'
            log.write_text('initializer contains nan in ordinary prose\nStep 49: loss=0.1, fm_loss=1e-3\n')
            parsed, _ = queue.visible_metrics(log)
            assert list(parsed) == [49]
            log.write_text('Step 50: loss=nan, fm_loss=1e-3\n')
            try:
                queue.visible_metrics(log)
            except FloatingPointError:
                pass
            else:
                raise AssertionError('Actual Step non-finite loss must fail')
    result = dict(status='PASS_QUEUE_CPU_R2', gpu_used=False, subprocesses_started=0,
        tests=['bounded FMsmoke/FM5000/FSsmoke/AUX5000/FS5000 order',
               'retry unique names, never resume/overwrite',
               'GPU6-only compute does not block GPU0-3',
               'selected GPU compute blocks launch',
               'only actual Step NaN triggers numerical failure'],
        source_sha256={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in
                       [Path(__file__), queue.HERE/'full_queue_r2.py']})
    with (target/'queue_r2_cpu_acceptance.json').open('x') as f:
        json.dump(result, f, indent=2); f.write('\n')
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
