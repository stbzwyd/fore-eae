"""New-dispatch-only A100 drain for the approved curveall pair.

No process control. Running jobs keep their state and leases. The pause ends
automatically only when both curveall jobs have genuine completion receipts
from their selected cluster. H20 completion is the verified final return,
never a fabricated A100 training terminal.
"""
import fnmatch
import json
from pathlib import Path

E = Path(__file__).resolve().parents[1]
POLICY = E/'validation/coverage_drain_20261109/POLICY.json'


def read(path):
    try:
        return json.loads(Path(path).read_text())
    except (OSError, ValueError):
        return {}


def active(policy=None):
    policy = read(POLICY) if policy is None else policy
    if not policy.get('enabled'):
        return False
    jobs = policy.get('release_by_placement', [])
    if jobs:
        placement = read(policy.get('placement_path')).get('jobs', {})
        def complete(job):
            cluster = placement.get(job['name'], {}).get('cluster')
            if cluster == 'a100':
                return read(job['a100_terminal']).get('status') == 'COMPLETE'
            if cluster == 'h20':
                verified = read(job['h20_verified'])
                return (verified.get('status') == 'PARAMS_ASSETS_PROMOTED' and
                        verified.get('checkpoint') == job['final_checkpoint'])
            return False
        return not all(complete(job) for job in jobs)
    targets = policy.get('release_after_complete', [])
    return not (targets and all(read(p).get('status') == 'COMPLETE' for p in targets))


def allow_new(scope, host, job=None, policy=None):
    policy = read(POLICY) if policy is None else policy
    if not host.startswith('a100-') or not active(policy):
        return True
    name = job.get('name', '') if isinstance(job, dict) else (job or '')
    for rule in policy.get('keep', []):
        if rule['scope'] == scope and host in rule['hosts'] and any(
            fnmatch.fnmatchcase(name, pattern) for pattern in rule['names']):
            return True
    return False
