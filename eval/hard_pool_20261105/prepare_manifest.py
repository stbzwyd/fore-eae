"""Bind existing frozen hard scenes and the three already evaluated checkpoints."""
import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SHARED = Path('/data/yandong.wang/workspace/fore/h20_shared_20261104')
SOURCE = SHARED/'validation/hard8_20261104_h20'
WORK = SOURCE/'elastic_20261105'


def main():
    os.umask(0); WORK.mkdir(parents=True, exist_ok=True)
    original = json.loads((SOURCE/'paired/JOBS.json').read_text())
    specs = [dict(json.loads(Path(e['job']).read_text()), source_job=e['job']) for e in original['jobs']]
    registry = ROOT/'eval/hard8_20261104/MODEL_REGISTRY_BN43_20261105.json'
    binding = json.loads(registry.read_text())['bottleneck43']
    for job in list(specs):
        if job['case'] == 'bottleneck42':
            specs.append(dict(job, case='bottleneck43', training_seed=43,
                checkpoint=binding['checkpoint'], service='craft', binding_source=str(registry)))
    tasks = json.loads((ROOT/'eval/hard8_20261104/PLAN.json').read_text())['tasks50']
    cases = ['fm42', 'bottleneck42', 'bottleneck43']
    specs.sort(key=lambda s: (s['kind'] != 'e1', tasks.index(s['tasks'][0]), s['replicate'], cases.index(s['case'])))
    jobs = []
    for index, job in enumerate(specs):
        old = Path(job['checkpoint']); suffix = str(old).split('/checkpoints/', 1)[1]
        choices = [SHARED/'checkpoints'/suffix, Path('/data/yandong_claude_xfer/fore_eae/checkpoints')/suffix, old]
        checkpoint = next((p for p in choices if (p/'params/_METADATA').is_file() and (p/'assets').is_dir()), None)
        if checkpoint is None: raise FileNotFoundError('Shared checkpoint not ready: '+str(old))
        task = job['tasks'][0]
        name = 'h5_'+task+'_'+job['case']+'_'+job['kind']+'r'+str(job['replicate'])
        jobs.append(dict(job, name=name, source_checkpoint=str(old), checkpoint=str(checkpoint),
            checkpoint_layout='params_assets_verified', checkpoint_evidence=[], task=task,
            out=str(WORK/'results'/name), batch_id='hard8_elastic_20261105',
            machine='UNBOUND_UNTIL_REAL_GPU_ALLOCATION', port_base=52000+index*20, source_batch=job['batch_id']))
    assert len(jobs) == 72
    for task in tasks:
        group = [j for j in jobs if j['task'] == task]
        assert len(group) == 9 and set(j['case'] for j in group) == set(cases)
    manifest = dict(batch='hard8_elastic_20261105', jobs=jobs, models=cases, tasks=tasks,
        same_host_rule='All three models of each task bind to the first host with an actual GPU lease',
        frozen_source_index=str(SOURCE/'paired/JOBS.json'), calibration_not_required_for_rollout=True,
        original_attempts_retained=True)
    text = json.dumps(manifest, indent=2)+'\n'; target = WORK/'MANIFEST.json'
    if target.exists() and target.read_text() != text: raise ValueError('Existing hard manifest differs')
    target.write_text(text)
    print(json.dumps(dict(status='READY', jobs=len(jobs), tasks=len(tasks), models=cases,
                         physical_checkpoints=sorted(set(j['checkpoint'] for j in jobs)))))


if __name__ == '__main__': main()
