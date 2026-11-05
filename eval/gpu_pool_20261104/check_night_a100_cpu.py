"""CPU checks for new A100 GPU admission; never invokes NVML or a worker."""
import ast
import fcntl
import importlib.util
import json
from pathlib import Path
import sys
import tempfile
from unittest.mock import Mock, patch

HERE = Path(__file__).resolve().parent
E = HERE.parents[1]
sys.path[:0] = [str(HERE), str(E/'training/scaleup_20261104')]
import admission


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, E/path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def main():
    node = load('night_node_test', 'eval/gpu_pool_20261104/a100_node.py')
    cf = load('night_cf_test', 'training/scaleup_20261104/collect_cf_multihost.py')
    train = load('night_train_test', 'training/scaleup_20261104/finite_queue.py')
    data = load('night_data_test', 'training/scaleup_20261104/queue_data.py')
    recovery = load('night_recovery_test', 'training/scaleup_20261104/recover_data_20261105.py')
    checks = []
    with patch.object(admission, 'allow_new_work', return_value=False), \
            patch.object(node.subprocess, 'Popen') as popen:
        assert node.launch(0, E/'unused.json') is None
        popen.assert_not_called()
    checks.append('Daytime node never launches a GPU worker')

    root = E/'validation/night_admission_20261105'
    root.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='cpu_', dir=root) as directory:
        lock = Path(directory)/'gpu0.lock'
        with patch.object(cf, 'gpu_lock_path', return_value=lock), \
                patch.object(admission, 'allow_new_work', return_value=False):
            assert cf.acquire_gpu('test-host', 0, {}, idle_check=lambda _: True) is None
            assert not lock.exists()
        checks.append('Daytime fresh acquisition does not even create a GPU lease')

        with patch.object(cf, 'gpu_lock_path', return_value=lock), \
                patch.object(admission, 'allow_new_work', side_effect=[True, False]):
            assert cf.acquire_gpu('test-host', 0, {}, idle_check=lambda _: True) is None
        with lock.open('a') as owner:
            fcntl.flock(owner, fcntl.LOCK_EX | fcntl.LOCK_NB)
            with patch.object(cf, 'gpu_lock_path', return_value=lock), \
                    patch.object(admission, 'allow_new_work', return_value=False):
                existing = cf.acquire_gpu('test-host', 0, {lock.resolve(): owner.fileno()},
                                          idle_check=lambda _: True)
                assert existing is not None
                existing.close()
        checks.append('Closing boundary releases a new lease; existing inherited lease continues')

    for module, core in [(train, train.core), (data, data.q)]:
        with patch.object(admission, 'allow_new_work', return_value=False), \
                patch.object(core, 'acquire') as acquire:
            assert module.acquire_nightly([0]) is None
            acquire.assert_not_called()
        handles = [Mock(), Mock()]
        with patch.object(admission, 'allow_new_work', side_effect=[True, False]), \
                patch.object(core, 'acquire', return_value=handles):
            assert module.acquire_nightly([0, 1]) is None
            for handle in handles:
                handle.close.assert_called_once()
    checks.append('Matched training and data queues recheck after acquisition and release on closure')

    with patch.object(admission, 'allow_new_work', return_value=False), \
            patch.object(recovery.cf, 'acquire_gpu') as acquire:
        assert recovery.acquire() is None
        acquire.assert_not_called()
    handles = [Mock() for _ in range(8)]
    with patch.object(admission, 'allow_new_work', side_effect=[True, False]), \
            patch.object(recovery.cf, 'acquire_gpu', side_effect=handles):
        assert recovery.acquire() is None
        for handle in handles:
            handle.close.assert_called_once()
    checks.append('Recovery push stage waits without consuming retries or retaining daytime locks')

    official = (E/'training/official_init_20261104/finite_queue.py').read_text()
    expanded_eval = (E/'validation/scaleup_20261104/eval_queue.py').read_text()
    assert 'prior.acquire_nightly(list(range(8)))' in official
    assert 'locks=data.acquire_nightly([gpu])' in expanded_eval
    for path in [E/'training/official_init_20261104/finite_queue.py',
                 E/'validation/scaleup_20261104/eval_queue.py']:
        ast.parse(path.read_text())
    checks.append('Official-init and expanded evaluation reuse the guarded new-lease entry')
    result = dict(status='PASS', checks=checks, gpu_started=False,
                  live_workers_stopped=False, policy=admission.decision())
    (root/'A100_CPU_CHECK.json').write_text(json.dumps(result, ensure_ascii=False, indent=2)+'\n')
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
