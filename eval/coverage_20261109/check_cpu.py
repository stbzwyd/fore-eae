"""Offline queue checks: no remote calls, model loads or GPUs."""
import ast
from collections import Counter
import hashlib
import importlib.util
import json
from pathlib import Path
import sys
import tempfile
import unittest.mock

HERE = Path(__file__).resolve().parent
E = HERE.parents[1]
sys.path.insert(0, str(HERE))
import register
import launch_job
import controller


def main():
    manifest, descriptors = register.build()
    assert manifest == register.read(register.W / 'MANIFEST.json')
    counts = Counter(j['model'] for j in manifest['jobs'])
    panels = Counter(j['panel'] for j in manifest['jobs'])
    assert panels == dict(held8=96, old_dev=8, core160=10), panels
    assert len(descriptors) == 114
    checks = []
    for model in manifest['models']:
        assert counts[model['name']] == (17 if model['group'] in ('A', 'B') else 3)
        for job in [j for j in manifest['jobs'] if j['model'] == model['name']]:
            d = descriptors[job['descriptor']]
            assert d == register.read(job['descriptor'])
            if model['group'] in ('C', 'D'):
                assert d['held8_locked'] and d['coverage_panel'] != 'held8'
            template = register.read(d['template_source'])
            for key in ['tasks', 'episodes', 'scene_panel', 'expert_panel']:
                if key in template:
                    assert d[key] == template[key], (job['name'], key)
            if d['coverage_panel'] == 'held8':
                command = ['python', '/frozen/view/eae_serve.py', '--checkpoint', d['checkpoint'], '--interface', d['interface']]
            else:
                command = ['python', str(E / 'eval/hard_pool_20261105/serve.py'), '--hard-service', 'coverage', '--checkpoint', d['checkpoint']]
            routed = launch_job.routed_command(command, d)
            assert str(launch_job.SERVICE) in routed
            assert routed[routed.index('--queries')+1] == str(model['query_count'] or 32)
            assert routed[routed.index('--interface')+1] == d['interface']
            assert '--hard-service' not in routed
            worker = ['python', str(E / 'eval/step_eval.py'), '--port', '56000']
            assert launch_job.routed_command(worker, d) == worker
    checks.append(dict(name='114_frozen_jobs_scope_and_routes', status='PASS', panels=dict(panels)))

    with tempfile.TemporaryDirectory(dir=register.W) as temp:
        root = Path(temp)
        cp = root / 'checkpoint'
        cp.mkdir()
        job = dict(checkpoint=str(cp), verified_receipt=str(root / 'VERIFIED.json'))
        assert not controller.checkpoint_ready(job)
        (cp / 'params').mkdir(); (cp / 'params/_METADATA').write_text('{}')
        (cp / '_CHECKPOINT_METADATA').write_text('{}'); (cp / 'assets').mkdir()
        assert not controller.checkpoint_ready(job)
        controller.c.atomic(root / 'VERIFIED.json', dict(status='PARAMS_ASSETS_PROMOTED', checkpoint=str(cp)))
        assert controller.checkpoint_ready(job)
    checks.append(dict(name='requires_verified_checkpoint_before_dispatch', status='PASS'))

    with tempfile.TemporaryDirectory(dir=register.W) as temp:
        root = Path(temp)
        with unittest.mock.patch.object(controller, 'W', root):
            for index, (summary, expected) in enumerate([
                ({'complete': False}, 'FAILED'),
                ({'complete': True}, 'COMPLETE'),
                ({'complete': True, 'valid_complete': False}, 'FAILED'),
            ]):
                name = 'exit_zero_' + str(index)
                directory = root / 'jobs' / name / 'attempt0'
                directory.mkdir(parents=True)
                controller.c.atomic(directory / 'EXIT.json', dict(returncode=0))
                controller.c.atomic(directory / 'STARTED.json', dict(host=controller.HOST, gpu=0))
                output = root / (name + '.json')
                controller.c.atomic(output, summary)
                state = controller.refresh(dict(name=name, summary=str(output)))
                assert state['status'] == expected, state
    checks.append(dict(name='exit_zero_requires_complete_valid_trajectories', status='PASS'))

    path = E / 'transfers/coverage_return_20261109/watch.py'
    spec = importlib.util.spec_from_file_location('coverage_return_check', path)
    returns = importlib.util.module_from_spec(spec); spec.loader.exec_module(returns)
    for model in manifest['models']:
        event = dict(status='EVAL_READY', name=model['name'], group=model['group'], model=model['model'],
            query_count=model['query_count'], training_seed=model['seed'], stage_steps=9000, total_steps=10000,
            panels=model['eval_panels'], checkpoint=str(returns.expected_checkpoint(model['name'])),
            held8_locked=model['group'] in ('C', 'D'), source_host='dsw-256310-866b558db4-kvnfm')
        returns.validate_event(event, model)
        if model['group'] in ('C', 'D'):
            bad = dict(event, panels=['held8_r0'])
            try:
                returns.validate_event(bad, model)
            except ValueError:
                pass
            else:
                raise AssertionError('C/D evaluation unlock was accepted')
        program = returns.workstation_program(model, event)
        ast.parse(program)
        assert 'fore-run' in program and 'relay_copy.py' in program
        assert '--exclude' in program and 'train_state/*' in program and 'pass_fds=' in program
        assert 'ssh ' not in program and 'login' not in program
    checks.append(dict(name='relay_program_and_ready_event_scope', status='PASS', cases=10))
    files = list(HERE.glob('*.py')) + [path]
    receipt = dict(status='PASS', gpu_started=False, remote_calls=0, checks=checks,
        source_sha256={str(p.relative_to(E)):hashlib.sha256(p.read_bytes()).hexdigest() for p in files})
    target = register.W / 'CPU_ACCEPTANCE_v2.json'
    with target.open('x') as f:
        json.dump(receipt, f, indent=2); f.write('\n')
    print(json.dumps(receipt, indent=2))


if __name__ == '__main__':
    main()
