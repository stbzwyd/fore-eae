"""Freeze official randomized dev8 plan or prepare matched E0/E1 job files; CPU only."""
import argparse
import json
from pathlib import Path
import sys

from runtime import E, HERE, ROBOTWIN, SCALE, annotate, artifact_sha, load_module, provenance


def prepare():
    base = load_module('_hard8_prepare_base', SCALE / 'prepare_eval.py')
    tasks = (E / 'eval/dev_8.txt').read_text().split()
    assert len(tasks) == len(set(tasks)) == 8
    forbidden_path = E / 'eval/scene_manifest_20261029_100pt/FORBIDDEN_SEEDS.json'
    forbidden = set(json.loads(forbidden_path.read_text())['forbidden_seeds'])
    candidates = {task: dict(first_seed=620000000 + i*100000, candidate_count=1000,
                            target_accepted=20) for i, task in enumerate(tasks)}
    assert not any(c['first_seed'] <= seed < c['first_seed']+c['candidate_count']
                   for c in candidates.values() for seed in forbidden)
    plan = annotate(dict(schema_version=1, batch_id='hard8_20261104_randomized_v1',
        status='CANDIDATES_FROZEN_NOT_ACCEPTED_SCENES', tasks50=tasks, tasks8=tasks,
        cf_train_tasks16=tasks, cf_unseen_tasks8=[], variant_tasks6=[],
        episodes=list(range(20)), e0_noise_replicates=[0, 1], e1_noise_replicates=[0],
        candidates=candidates, core_models=['fm42', 'bottleneck42'],
        preliminary_models=['fm42', 'bottleneck42'], e1_cases_per_model=160,
        e0_scenes_per_model=160, e0_scene_noise_pairs_per_model=320,
        historical_exclusion=str(forbidden_path), historical_exclusion_sha256=base.sha(forbidden_path),
        seed_reservation='620000000..620700999 evaluation only; disjoint from scaleup 610000000..614900999 and training 2000000..2000049',
        scene_selection='First20 stable original-expert successes per task under demo_randomized; no learned policy filtering',
        e0_support_rule='Reuse unchanged step criteria; unsupported conditions separate; arm/object expert feasibility on same hard expert cache',
        clean_expert_reuse=False, hard_is_official_config='demo_randomized',
        standard_instruction_type='unseen', e0_step_caption_is_separate_from_standard_task_instruction=True,
        h20_shared_root='/data/yandong_claude_xfer/fore_eae',
        default_scene_output='/data/yandong_claude_xfer/fore_eae/validation/hard8_20261104_h20/fresh_scenes'))
    base.write(HERE / 'PLAN.json', plan)
    base.write(HERE / 'EVAL_PLAN.json', plan)
    registry = json.loads((SCALE / 'MODEL_REGISTRY.json').read_text())
    base.write(HERE / 'MODEL_REGISTRY.json', {name: registry[name] for name in ('fm42', 'bottleneck42')})
    assets = dict(background_unseen=str(ROBOTWIN / 'assets/background_texture/unseen'),
        background_unseen_count=len(list((ROBOTWIN / 'assets/background_texture/unseen').glob('*.png'))),
        clutter_catalog=str(ROBOTWIN / 'assets/objects/objaverse/list.json'),
        clutter_catalog_exists=(ROBOTWIN / 'assets/objects/objaverse/list.json').is_file(),
        tasks_exist={task: (ROBOTWIN / 'envs' / (task+'.py')).is_file() for task in tasks})
    base.write(HERE / 'ASSET_INVENTORY.json', assets)
    print(json.dumps(dict(status='PREPARED', tasks=len(tasks), scenes=160, gpu_started=False,
                         plan=str(HERE / 'PLAN.json')), indent=2))


def jobs(args):
    module = load_module('_hard8_prepare_jobs', SCALE / 'prepare_eval.py')
    module.HERE = HERE
    module.sha = artifact_sha
    write = module.write
    module.write = lambda path, value: write(path, annotate(value))
    return module.jobs(args)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='command', required=True)
    sub.add_parser('prepare')
    addition = sub.add_parser('append-bn43')
    addition.add_argument('--root', type=Path, required=True)
    job = sub.add_parser('jobs')
    job.add_argument('--scene-root', type=Path, required=True)
    job.add_argument('--output', type=Path, required=True)
    job.add_argument('--models', type=Path, default=HERE / 'MODEL_REGISTRY.json')
    job.add_argument('--select', default='fm42,bottleneck42')
    job.add_argument('--label', required=True)
    job.add_argument('--machine', choices=['a100-3', 'h20-3', 'h20-4'], required=True)
    job.add_argument('--tasks')
    job.add_argument('--e0-only', action='store_true')
    args = parser.parse_args()
    if args.command == 'append-bn43':
        from append_bn43 import prepare as append
        print(json.dumps(append(args.root), indent=2))
        return
    return prepare() if args.command == 'prepare' else jobs(args)


if __name__ == '__main__':
    main()
