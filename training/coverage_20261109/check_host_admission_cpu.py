"""Four CPU-only contracts for pausing new work while preserving a final stage."""
import ast
import datetime as dt
import json
from pathlib import Path
import tempfile
from unittest.mock import patch
import worker
import placement


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value))


def main():
    checks = {}
    policy = json.loads(worker.gpu_admission.POLICY_PATH.read_text())
    policy['host_modes']['h20-3'] = 'paused'
    with patch.object(worker.gpu_admission, 'POLICY_PATH') as path, \
         patch.object(worker.gpu_admission.socket, 'gethostname', return_value=worker.gpu_admission.HOSTS['h20-3']), \
         patch.object(worker.core, 'gpu_snapshot', side_effect=AssertionError('No GPU probe for paused allocation')):
        path.exists.return_value = True
        path.read_text.return_value = json.dumps(policy)
        assert worker.claim_gpu() == (None, [])
        assert worker.acquire([0, 1, 2, 3]) is None
        assert not placement.gpu_idle_eight()
    checks['h203_new_leases_denied_before_gpu_probe'] = True
    for host in worker.gpu_admission.HOSTS:
        assert worker.gpu_admission.decision(policy=policy, host_key=host)['allowed'] == (host != 'h20-3')
    checks['other_six_hosts_unchanged'] = True
    tree = ast.parse(Path(worker.__file__).read_text())
    execute = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == 'execute')
    assert not any(isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute) and
                   n.func.attr in ('allow_new_work', 'decision', 'acquire', 'claim_gpu') for n in ast.walk(execute))
    assert any(isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute) and
               n.func.attr == 'run_child' for n in ast.walk(execute))
    checks['existing_execute_stage_chain_no_new_admission_gate'] = True
    with tempfile.TemporaryDirectory() as temp:
        root = Path(temp)
        job = dict(name='fixture', group='A', model='plain', query_count=0, seed=42,
                   manifest='fixture.json', eval_panels=['held8_r0'])
        directory = root/'runtime/jobs/fixture'
        stage = directory/'jobs/main'
        log = root/'train.log'; log.write_text('loss=0.001\n')
        write(directory/'ASSIGNED.json', {'host':worker.HOST})
        for prior in ('smoke50', 's1'):
            write(directory/'jobs'/prior/'TERMINAL.json', {'status':'COMPLETE'})
        write(stage/'STARTED.json', {'log':str(log), 'owner':{'pid':-1}})
        registry = {'jobs':[job]}
        with patch.object(worker, 'RUNTIME', root/'runtime'), patch.object(worker, 'SHARED', root/'shared'), \
             patch.object(worker, 'event'), patch.object(worker.core, 'run_child', side_effect=AssertionError('No new stage')):
            assert not worker.finalize_paused_main(registry)
            assert not (directory/'TERMINAL.json').exists()
            write(directory/'CURRENT.json', {'phase':'RUNNING_main', 'gpus':[0,1,2,3],
                'child':{'pid':-1}, 'cards':{'0':['0','GPU-fixture']}, 'utc':'old'})
            with patch.object(worker.core, 'alive', return_value=True), \
                 patch.object(worker.core, 'gpu_snapshot', side_effect=AssertionError('No extra GPU query')):
                assert not worker.finalize_paused_main(registry)
            heartbeat=worker.read(directory/'CURRENT.json')
            assert heartbeat['phase']=='RUNNING_main' and heartbeat['gpus']==[0,1,2,3]
            assert heartbeat['draining_existing_main'] and heartbeat['utc']!='old'
            assert not (directory/'TERMINAL.json').exists()
            write(stage/'EXIT.json', {'returncode':0})
            assert not worker.finalize_paused_main(registry)
            assert worker.read(directory/'CURRENT.json')['phase'] == 'WAIT_FINAL_CHECKPOINT'
            assert not (directory/'TERMINAL.json').exists()
            checkpoint = root/'shared/checkpoints/pi05_aloha_full_base/fixture/9000'
            for part in ('_CHECKPOINT_METADATA', 'params/_METADATA', 'assets/stats.json'):
                write(checkpoint/part, {})
            assert worker.finalize_paused_main(registry) == ['fixture']
            assert worker.read(directory/'TERMINAL.json')['status'] == 'COMPLETE'
            assert worker.read(root/'runtime/eval_requests/fixture.json')['status'] == 'EVAL_READY'
            (directory/'TERMINAL.json').unlink(); (stage/'TERMINAL.json').unlink()
            (root/'runtime/eval_requests/fixture.json').unlink()
            write(stage/'EXIT.json', {'returncode':1})
            worker.finalize_paused_main(registry)
            assert worker.read(directory/'TERMINAL.json')['status'] == 'FAILED'
            assert not (root/'runtime/eval_requests/fixture.json').exists()
            # A failure is immutable even if a later caller presents exit zero.
            write(stage/'EXIT.json', {'returncode':0})
            assert not worker.finalize_paused_main(registry)
            assert worker.read(directory/'TERMINAL.json')['status'] == 'FAILED'
    checks['paused_main_requires_exit_and_checkpoint_preserves_failure'] = True
    result = dict(utc=dt.datetime.now(dt.timezone.utc).isoformat(), status='PASS', checks=checks, gpu_used=False)
    output = worker.ROOT/'validation/h203_drain_20261109/CPU_ADMISSION_CHECK.json'
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2)+'\n')
    print(json.dumps(result))


if __name__ == '__main__':
    main()
