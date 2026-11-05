"""Append seed43 to the frozen hard batch; no baseline or scene regeneration."""
import hashlib
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
REGISTRY = HERE/'MODEL_REGISTRY_BN43_20261105.json'
ADDITION = 'bn43_20261105'
COMBINED = 'paired_with_bn43_20261105'


def read(path):
    return json.loads(Path(path).read_text())


def write_once(path, value):
    path = Path(path)
    data = (json.dumps(value, ensure_ascii=False, indent=2)+'\n').encode()
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        if path.read_bytes() != data:
            raise ValueError('Frozen addition differs: '+str(path))
    else:
        with path.open('xb') as stream:
            stream.write(data)


def pending(root):
    return REGISTRY.is_file() and not (Path(root)/ADDITION/'ALL_TERMINAL.json').exists()


def prepare(root, registry_path=REGISTRY):
    root = Path(root)
    original_path = root/'paired/JOBS.json'
    original = read(original_path)
    registry = read(registry_path)
    if set(registry) != {'bottleneck43'}:
        raise ValueError('The sidecar only authorizes bottleneck43')
    binding = registry['bottleneck43']
    if (Path(binding['checkpoint']).parent.name, Path(binding['checkpoint']).name) != (
            'craft_20261104_obj14_fmonly_s43', '4000') or binding['service'] != 'craft':
        raise ValueError('Unexpected seed43 checkpoint identity')
    source_jobs = [(entry, read(entry['job'])) for entry in original['jobs']]
    selected = [(entry, job) for entry, job in source_jobs if job['case'] == 'bottleneck42']
    if not selected:
        raise ValueError('Frozen hard batch has no bottleneck42 jobs to match')
    port_base = max(job.get('port_base', 50000) for _, job in source_jobs)+10
    added = []
    for i, (entry, job) in enumerate(selected):
        if '_bottleneck42_' not in job['name']:
            raise ValueError('Unexpected existing hard job name')
        name = job['name'].replace('_bottleneck42_', '_bottleneck43_', 1)
        new = dict(job, name=name, case='bottleneck43', checkpoint=binding['checkpoint'],
            service=binding['service'], training_seed=43, out=str(root/ADDITION/'results'/name), port_base=port_base+10*i)
        for key in ('checkpoint_receipt', 'checkpoint_layout', 'interface'):
            if key in binding:
                new[key] = binding[key]
            else:
                new.pop(key, None)
        target = root/ADDITION/'jobs'/f'{name}.json'
        write_once(target, new)
        added.append(dict(name=name, job=str(target)))
    write_once(root/ADDITION/'MODEL_REGISTRY.json', registry)
    write_once(root/ADDITION/'JOBS.json', dict(original, jobs=added))
    write_once(root/COMBINED/'JOBS.json', dict(original, jobs=original['jobs']+added))
    receipt = dict(status='APPENDED_ONLY', added_jobs=len(added),
        original_index=str(original_path), original_sha256=hashlib.sha256(original_path.read_bytes()).hexdigest(),
        original_jobs_reused_unchanged=True, same_machine_batch_scenes_noise=True,
        new_scene_generation=False, baseline_rerun=False, models=['fm42', 'bottleneck42', 'bottleneck43'])
    write_once(root/ADDITION/'PREPARED.json', receipt)
    return receipt
