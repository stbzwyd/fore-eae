"""Frozen 114-job evaluation registry for the ten approved coverage trials.

A/B: held8 two noise replicates plus core160. C/D: old development E0 two
replicates plus core160, with no held8 descriptor generated at all.
"""
import copy
import datetime as dt
import hashlib
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
E = HERE.parents[1]
W = E / 'validation/coverage_20261109'
REGISTRY = E / 'training/coverage_20261109/REGISTRY.json'
PY = '/data/yandong.wang/workspace/shared/envs/openpi-fore-v2/bin/python'


def read(path):
    return json.loads(Path(path).read_text())


def frozen(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        if read(path) != value:
            raise ValueError('Refusing to change frozen registration: ' + str(path))
        return
    with path.open('x') as f:
        json.dump(value, f, indent=2)
        f.write('\n')


def build():
    registry = read(REGISTRY)
    held = read(E / 'validation/scaleup_20261104/EVAL_PLAN.json')['cf_unseen_tasks8']
    descriptors = {}
    jobs = []
    references = {}
    for model_index, model in enumerate(registry['jobs']):
        name = model['name']
        cp = E / 'checkpoints/pi05_aloha_full_base' / name / '9000'
        panels = []
        if model['group'] in ('A', 'B'):
            for task in held:
                for rep in (0, 1):
                    panels.append(('held8', task, rep,
                        E / 'validation/unseen_e0_20261106/descriptors' / f'unseen1106_P_{task}_r0.json'))
        else:
            assert model['group'] in ('C', 'D') and model['held8_locked']
            for rep in (0, 1):
                panels.append(('old_dev', None, rep,
                    E / 'validation/p_continue_20261107/descriptors' / f'pnext_20261107_9000_e0_r{rep}.json'))
        panels.append(('core160', None, 0,
            E / 'validation/p_continue_20261107/descriptors/pnext_20261107_9000_e1_r0.json'))
        assert len(panels) == (17 if model['group'] in ('A', 'B') else 3)
        for panel, task, rep, template in panels:
            suffix = f'{panel}_{task}_r{rep}' if task else f'{panel}_r{rep}'
            label = name + '__' + suffix
            descriptor = copy.deepcopy(read(template))
            descriptor.update(name=label, case=name, model_group=model['group'],
                coverage_group=model['group'], training_seed=model['seed'],
                checkpoint=str(cp), out=str(W / 'results' / name / label),
                batch_id='coverage_20261109_' + panel, machine='a100_cluster',
                replicate=rep, service='coverage',
                interface='raw_prefix' if model['model'] == 'plain' else 'bottleneck',
                query_count=model['query_count'], query_count_for_service=model['query_count'] or 32,
                coverage_panel=panel, held8_locked=model['group'] in ('C', 'D'),
                total_training_updates=10000, stage_training_updates=9000,
                port_base=54000 + len(jobs)*40, max_retries=0,
                gpu_count=1, gpus_per_job=1, sims_per_gpu=1,
                template_source=str(template),
                template_sha256=hashlib.sha256(template.read_bytes()).hexdigest(),
                comparison_protocol='Reuse frozen scenes, experts, conditions and noise from template; new model only')
            for stale in ('checkpoint_evidence', 'source_original_job', 'reference_P', 'requires', 'gpu'):
                descriptor.pop(stale, None)
            path = W / 'descriptors' / (label + '.json')
            descriptors[str(path)] = descriptor
            jobs.append(dict(name=label, model=name, group=model['group'], panel=panel,
                kind=descriptor['kind'], priority=[model['priority'], 0 if panel == 'held8' else 1, len(jobs)],
                descriptor=str(path), checkpoint=str(cp),
                verified_receipt=str(E / 'transfers/coverage_return_20261109/jobs' / name / 'VERIFIED.json'),
                summary=str(Path(descriptor['out']) / 'summary.json'),
                command=[PY, '-B', '-u', str(HERE / 'launch_job.py'), '--job', str(path), '--gpu', '{gpu}']))
            references[str(template)] = descriptor['template_sha256']
    assert len(jobs) == 114
    return dict(protocol='coverage_20261109_frozen_v1', jobs=jobs,
                models=registry['jobs'], counts=dict(A_B=102, C_D=12, total=114),
                reference_templates_sha256=references,
                held8_policy='Only A/B descriptors; C/D development selection cannot auto-enqueue held8',
                original_expanded_plain_core_priority='Reserve capacity for expandedplain_20261109_core_e1_r0 until it is running or complete'), descriptors


def main():
    manifest, descriptors = build()
    for path, value in descriptors.items():
        frozen(Path(path), value)
    frozen(W / 'MANIFEST.json', manifest)
    print(json.dumps(dict(status='REGISTERED', jobs=len(manifest['jobs']), path=str(W / 'MANIFEST.json'))))


if __name__ == '__main__':
    main()
