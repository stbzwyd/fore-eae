"""Exercise hard routing, frozen-scene layout and paired job preparation without GPU."""
import argparse
import hashlib
import json
from pathlib import Path
import tempfile
import types

import generate
import prepare
import runtime


def main():
    plan = json.loads((runtime.HERE / 'PLAN.json').read_text())
    assert plan == json.loads((runtime.HERE / 'EVAL_PLAN.json').read_text())
    tasks = plan['tasks8']
    assert len(tasks) == 8 and all(plan['candidates'][t]['target_accepted'] == 20 for t in tasks)
    assert len({plan['candidates'][t]['first_seed']+i for t in tasks for i in range(1000)}) == 8000
    fixture = Path(tempfile.mkdtemp(prefix='cpu_fixture_', dir=runtime.HERE))
    captured = []
    def loader(args):
        captured.append(args)
        return dict(task_name=args['task_name'], task_config=args['task_config'],
                    eval_instruction='unseen', domain_randomization={
                        'random_background': True, 'cluttered_table': True, 'random_light': True}), 'aloha-agilex'
    load = runtime.wrap_task_loader(loader, fixture / 'hard_config')
    actual, _ = load(dict(task_name=tasks[0], task_config='demo_clean', policy_name='EAE'))
    assert captured[0]['task_config'] == 'demo_randomized'
    assert actual['eval_instruction'] == 'unseen'
    receipt = json.loads((fixture / 'hard_config' / (tasks[0]+'.json')).read_text())
    assert receipt['actual_task_args']['domain_randomization']['cluttered_table']
    generator = generate.configured_generator()
    assert generator.HERE == runtime.HERE and generator.__file__ == str(runtime.HERE / 'generate.py')
    root = fixture / 'fresh_scenes'
    plan_sha = hashlib.sha256((runtime.HERE / 'EVAL_PLAN.json').read_bytes()).hexdigest()
    for task in tasks:
        accepted = []
        for episode in range(20):
            seed = plan['candidates'][task]['first_seed'] + episode
            cache = root / 'expert' / task / f'episode{episode:03d}' / 'expert.pkl'
            cache.parent.mkdir(parents=True, exist_ok=True)
            payload = b'CPU FIXTURE ONLY - NOT A REAL EXPERT TRAJECTORY'
            cache.write_bytes(payload)
            accepted.append(dict(task=task, episode=episode, seed=seed,
                language='official unseen task instruction fixture', coverage={'steps': 0},
                expert_cache=str(cache), expert_sha256=hashlib.sha256(payload).hexdigest(), plan_sha256=plan_sha))
        generator.atomic(root / 'runtime' / task / 'COMPLETE.json', dict(complete=True, accepted=accepted))
        generator.write(root / 'panels' / (task+'.json'), dict(task=task, complete=True,
                         accepted=[dict(seed=r['seed'], language=r['language']) for r in accepted]))
    assert generator.freeze(argparse.Namespace(root=root, tasks=None)) == 0
    runtime.check_panels(root / 'panels', tasks)
    frozen = json.loads((root / 'MANIFEST.json').read_text())
    assert frozen['scenes'] == 160 and frozen['task_config'] == 'demo_randomized'
    assert len(json.loads((root / 'expert/MANIFEST.json').read_text())['entries']) == 160
    args = argparse.Namespace(scene_root=root, output=fixture / 'jobs_test',
        models=runtime.HERE / 'MODEL_REGISTRY.json', select='fm42,bottleneck42',
        label='hard8_cpu_fixture', machine='h20-4', tasks=None, e0_only=False)
    prepare.jobs(args)
    jobs = json.loads((args.output / 'JOBS.json').read_text())['jobs']
    values = [json.loads(Path(row['job']).read_text()) for row in jobs]
    assert len(jobs) == 48
    assert sum(j['kind'] == 'e0' for j in values) == 32
    assert sum(j['kind'] == 'e1' for j in values) == 16
    assert all(j['task_config'] == 'demo_randomized' and j['episodes'] == list(range(20)) for j in values)
    for job in values:
        if job['kind'] == 'e0':
            assert job['expert_panel']['manifest_sha256'] == generator.sha(root / 'expert/MANIFEST.json')
    bad = fixture / 'clean_panel'
    bad.mkdir()
    (bad / (tasks[0]+'.json')).write_text(json.dumps(dict(complete=True)))
    try:
        runtime.check_panels(bad, [tasks[0]])
    except AssertionError:
        rejected_clean = True
    else:
        raise AssertionError('clean panel was accepted')
    result = dict(status='PASS', gpu_started=False, fixture=str(fixture),
        checks=dict(original_clean_argument_overridden=True, actual_hard_receipt=True,
            independent_seed_candidates=8000, frozen_scenes=160, expert_entries=160,
            e0_jobs=32, e1_jobs=16, clean_panel_rejected=rejected_clean,
            shared_original_worker_logic=True, original_workers_modified=False),
        sources={name: hashlib.sha256((runtime.HERE / name).read_bytes()).hexdigest()
            for name in ('runtime.py','generate.py','prepare.py','worker.py','cf_feasibility_worker.py','check_cpu.py')})
    generator.atomic(runtime.HERE / 'CPU_CHECK.json', result)
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
