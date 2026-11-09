"""New-dispatch-only A100 drain for the approved curveall pair.

No process control. Running jobs keep their state and leases. The pause ends
automatically only when both curveall jobs have genuine COMPLETE receipts.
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
