"""Focused CPU checks; never launches or claims a GPU."""
import ast
import json
import subprocess
import sys
import tempfile
from pathlib import Path
from protocol import BASE, E, H, OLD, W, atomic, immutable_descriptor, read, resolve, sha, summarize
import guard
import report


def main():
    checks = []
    manifest = read(W / 'MANIFEST.json')
    contract = read(BASE / 'official_eval_contract.json')
    assert len(manifest['jobs']) == 200
    for task in contract['terminal_tasks']:
        jobs = [j for j in manifest['jobs'] if j['task'] == task]
        assert len(jobs) == 4 and len({j['assigned_host'] for j in jobs}) == 1
        for model in ('expanded_plain', 'expanded_bn'):
            pair = [immutable_descriptor(j) for j in jobs if j['model'] == model]
            episodes = [ep for d in pair for ep in d['episodes']]
            assert sorted(episodes) == list(range(100)) and len(set(episodes)) == 100
    checks.append('200_stage_jobs_two_models_exact50x100_no_duplicate_episode_ranges_paired_host')
    assert read(W / 'CONTRACT_CHECK.json')['first20_exact_scene_seed_language_equal']
    assert read(W / 'BASELINE_REUSE.json')['successes'] == 3496
    assert read(W / 'BASELINE_REUSE.json')['episodes'] == 5000
    for name in ('worker.py', 'serve.py'):
        assert (H / name).read_bytes() == (E / 'eval/scaleup50_reuse_20261110' / name).read_bytes()
    checks.append('first20_exact_match_B0_3496_of5000_and_unchanged_native_worker_server')
    completed, reused = 0, 0
    for job in manifest['jobs']:
        if job['stage'] == 'first20':
            value = summarize(immutable_descriptor(job))
            completed += value['episodes']
            reused += value['reused_episodes']
    assert completed == reused
    checks.append('all_present_first20_rows_validated_checkpoint_scene_language_noise_descriptor_SHA_and_reused_in_place')
    first_job = next(j for j in manifest['jobs'] if j['stage'] == 'first20')
    descriptor = immutable_descriptor(first_job)
    scene = contract['panels'][descriptor['task']]['scenes'][0]
    assert resolve(descriptor, scene)['reused_first20']
    wrong = dict(scene, seed=scene['seed'] + 1)
    try:
        resolve(descriptor, wrong)
        raise RuntimeError('Mismatched seed was incorrectly reused')
    except AssertionError:
        pass
    with tempfile.TemporaryDirectory(dir=W, prefix='cpu_reuse_check_') as temporary:
        duplicate_descriptor = dict(descriptor, out=temporary)
        duplicate = Path(temporary) / 'episodes' / descriptor['task'] / 'episode000/result.json'
        atomic(duplicate, {})
        try:
            resolve(duplicate_descriptor, scene)
            raise RuntimeError('Duplicate scene silently accepted')
        except AssertionError:
            pass
    checks.append('wrong_scene_and_duplicate_old_new_results_rejected')
    assert not guard.released() and guard.confirmation_ready()
    core = read(E / 'validation/core_mainrest480_20261112/MANIFEST.json')['jobs'][0]
    assert core['name'] in guard.mainrest_blockers(core['assigned_host'], lambda root, job: ('PENDING', None))
    assert not guard.mainrest_blockers(core['assigned_host'], lambda root, job: ('RUNNING', job['assigned_host']))
    checks.append('dispatch_held_no_h203_core_pending_priority_and_first20_only_selection_rule_frozen')
    outcomes, weights = report.distribution(2, 1, 1)
    assert dict(zip(outcomes, weights)) == {-2: 0.25, 0: 0.5, 2: 0.25}
    assert report.ci({('task', 0): 1, ('task', 1): 1}) == [100.0, 100.0]
    checks.append('paired_bootstrap_distribution_matches_exact_two_scene_enumeration')
    for stage in ('first20', 'confirm80'):
        job = next(j for j in manifest['jobs'] if j['stage'] == stage)
        plan = json.loads(subprocess.check_output([sys.executable, '-B', str(H / 'launch_job.py'),
            '--job', job['descriptor'], '--gpu', '0', '--plan'], text=True))
        assert not plan['gpu_started'] and plan['execute_steps'] == 50
    for path in H.glob('*.py'):
        ast.parse(path.read_text())
    checks.append('all_python_syntax_and_two_stage_no_GPU_launch_plans')
    atomic(W / 'CPU_CHECK.json', dict(status='PASS', checks=checks, present_first20=completed,
        all_reused_without_copy=reused, missing_first20=2000-completed, new_confirm80=8000,
        old_queue_pause=read(OLD / 'pause_20261111/PAUSE.json'), gpu_started=False,
        code_sha256={p.name: sha(p) for p in sorted(H.glob('*.py'))}))
    print(json.dumps(dict(status='PASS', checks=len(checks), reused=reused, missing_first20=2000-completed)))


if __name__ == '__main__':
    main()
