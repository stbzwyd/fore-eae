"""Freeze the authorized main_rest extension; never edit an earlier result."""
import copy
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

H = Path(__file__).resolve().parent
E = H.parents[1]
W = E / 'validation/core_mainrest480_20261112'
PYTHON = E.parents[3] / 'shared/envs/openpi-fore-v2/bin/python'
MODELS = ('B0', 'expanded_plain', 'expanded_bn', 'P9000', 'bn9000')
TASK_HOST = {
    'beat_block_hammer': 'a100-3',
    'blocks_ranking_size': 'a100-1',
    'click_alarmclock': 'a100-2',
    'click_bell': 'a100-3',
    'handover_block': 'a100-1',
    'move_can_pot': 'a100-2',
    'move_pillbottle_pad': 'a100-3',
    'move_stapler_pad': 'a100-1',
}
SMOKE = 'coremainrest_B0__beat_block_hammer'


def read(p):
    return json.loads(Path(p).read_text())


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def frozen(p, value):
    p.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(value, indent=2) + '\n'
    if p.exists():
        assert p.read_text() == text, 'Frozen registry differs: ' + str(p)
    else:
        p.write_text(text)


def register():
    ready_path = E / 'eval/scene_manifest_20261029_100pt/READY.json'
    ready = read(ready_path)
    assert ready['status'] == 'PASS'
    panel = ready['panels']['main_rest']
    assert panel['episodes'] == list(range(40, 100))
    assert sha(ready['manifest']) == ready['manifest_sha256']
    source_path = E / 'validation/closed_loop_20261110/descriptors/closed1110_B0__core160_r0.json'
    source = read(source_path)
    # closed_loop already defines these exact model/config pairs. Its B0
    # launcher corrects the historical check descriptor to effective base.
    import importlib.util
    spec = importlib.util.spec_from_file_location('closed_loop_registry', E / 'eval/closed_loop_20261110/register.py')
    closure = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(closure)
    jobs = []
    for task_index, (task, host) in enumerate(TASK_HOST.items()):
        task_source = Path(panel['scene_panel']) / (task + '.json')
        assert sha(task_source) == ready['source_sha256'][str(task_source)]
        for model_index, model in enumerate(MODELS):
            info = closure.MODELS[model]
            checkpoint = str(info['checkpoint'])
            name = f'coremainrest_{model}__{task}'
            d = copy.deepcopy(source)
            d.update(name=name, case=model, model=model, checkpoint=checkpoint,
                     service=info['service'], interface=info['interface'],
                     variant='base' if model == 'B0' else 'check',
                     model_group='CORE_MAINREST', coverage_group='CORE_MAINREST',
                     coverage_panel='core_mainrest480', closure_panel='core160',
                     tasks=[task], episodes=panel['episodes'], scene_panel=panel['scene_panel'],
                     out=str(W / 'results' / model / name), machine=host,
                     batch_id='core_mainrest480_20261112', panel='main_rest',
                     port_base=46000 + task_index * 200 + model_index * 16,
                     max_retries=0, execute=25, sims_per_gpu=1,
                     source_original_job=source['name'],
                     source_descriptor=str(source_path), source_descriptor_sha256=sha(source_path),
                     query_count=0 if model == 'B0' else 32,
                     query_count_for_service=32, total_training_updates=30000 if model == 'B0' else 10000,
                     stage_training_updates=30000 if model == 'B0' else 10000,
                     purpose='Independent core main_rest confirmation; original core protocol, new ep40–99',
                     comparison_protocol='Five models per task on one host; core execute25, original scene text/noise/task limits; no training')
            descriptor = W / 'descriptors' / (name + '.json')
            frozen(descriptor, d)
            jobs.append(dict(name=name, model=model, task=task, group='CORE_MAINREST',
                             panel='core_mainrest480', kind='e1', priority=[task_index, model_index],
                             checkpoint=checkpoint, assigned_host=host, requires_verified_return=False,
                             descriptor=str(descriptor), summary=str(Path(d['out']) / 'summary.json'),
                             purpose=d['purpose'],
                             command=[str(PYTHON), '-B', '-u', str(H / 'launch_job.py'), '--job', str(descriptor), '--gpu', '{gpu}']))
    manifest = dict(authorization='claude-core-mainrest480-confirm-20261112',
                    group='CORE_MAINREST', jobs=jobs, models=list(MODELS), task_hosts=TASK_HOST,
                    smoke_job=SMOKE, smoke_episode=40, episodes_per_job=60,
                    episodes_per_model=480, total_episodes=2400,
                    scene_ready=str(ready_path), scene_ready_sha256=sha(ready_path),
                    scene_manifest=ready['manifest'], scene_manifest_sha256=ready['manifest_sha256'],
                    unique_scene_count=480, no_training=True,
                    source_contract='closed_loop_20261110 core160, including effective B0 base override')
    frozen(W / 'MANIFEST.json', manifest)
    frozen(W / 'DISPATCH_RELEASE.json', dict(release=True, authorization=manifest['authorization'],
                                           condition='CPU contract plus complete first actual scene; automatic remaining dispatch'))
    print(json.dumps(dict(manifest=str(W / 'MANIFEST.json'), jobs=len(jobs), scenes=2400, smoke=SMOKE)))


if __name__ == '__main__':
    register()
