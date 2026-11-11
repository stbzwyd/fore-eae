"""User's final experiment scope; execution shards do not expand the panel."""
import json
from pathlib import Path

E = Path(__file__).resolve().parents[2]
POLICY = Path(__file__).with_name('FREEZE.json')
CORE_PARENT = 'closed1110_nocf_20261110_bn_s42__core160_r0'
SHARDS = E/'validation/closed_loop_20261110/core160_parallel_20261111/MANIFEST.json'


def read(path):
    try:
        return json.loads(Path(path).read_text())
    except FileNotFoundError:
        return {}


def active():
    return read(POLICY).get('status') == 'EXPERIMENTS_FROZEN_BY_USER'


def allows(job):
    policy = read(POLICY)
    if policy.get('status') != 'EXPERIMENTS_FROZEN_BY_USER':
        return True
    if job.get('name') in policy.get('allowed_new_job_names', []):
        return True
    if (job.get('freeze_parent_job') == CORE_PARENT
            and job.get('model') == 'nocf_20261110_bn_s42'
            and job.get('panel') == 'core160'):
        return any(j.get('name') == job.get('name')
                   and j.get('freeze_parent_job') == CORE_PARENT
                   for j in read(SHARDS).get('jobs', []))
    return False


def attempts_allowed(job):
    # Two total attempts = original run plus the one authorized technical retry.
    return 2 if active() else 4


def training_guard():
    if active():
        print(json.dumps({'status': 'FROZEN_BY_USER', 'new_training_allowed': False}))
        raise SystemExit(0)
