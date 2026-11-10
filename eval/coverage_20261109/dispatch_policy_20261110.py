"""New-allocation policy only; immutable registries and live workers are retained."""
import json
from pathlib import Path

E = Path(__file__).resolve().parents[2]
OVERLAY = E / 'validation/coverage_20261109/DISPATCH_OVERLAY_20261110.json'


def read(path):
    try:
        return json.loads(Path(path).read_text())
    except FileNotFoundError:
        return {}


def external_assignment(job):
    assignment = read(OVERLAY).get('external_models', {}).get(job.get('model', job.get('case')))
    return assignment if assignment and assignment.get('status') in ('RESERVED_EXTERNAL', 'ASSIGNED_EXTERNAL') else None


def rank(job):
    name = job['name']
    if name == 'curve4_20261109_bn_s42__core160_r0':
        return 0
    if name == 'curveall_20261109_plain_s42__core160_r0':
        return 1
    if job.get('group') == 'IOQ' and (job.get('panel') == 'added8' or job.get('final_report_only')):
        return 2
    if job.get('model') == 'curveall_20261109_bn_s42':
        return 3
    return 4


def sort_key(job):
    return (rank(job), *job.get('priority', []))


def entries():
    for area in ('coverage_20261109', 'ioq_20261109'):
        directory = E / 'validation' / area
        jobs = read(directory / 'MANIFEST.json').get('jobs', [])
        if area == 'ioq_20261109':
            jobs += read(directory / 'final_20261110/FINAL_MANIFEST.json').get('jobs', [])
        for job in jobs:
            yield area, directory, job


def phase(directory, job):
    """Read durable ownership, not a possibly stale node dashboard."""
    root = directory / 'jobs' / job['name']
    terminal = read(root / 'TERMINAL.json')
    if terminal:
        return terminal.get('status'), terminal.get('host')
    for attempt in range(4):
        run = root / ('attempt' + str(attempt))
        if read(run / 'EXIT.json'):
            continue
        started = read(run / 'STARTED.json')
        if started:
            return 'RUNNING', started.get('host')
        break
    if external_assignment(job):
        return 'RESERVED_EXTERNAL', None
    cp = Path(job['checkpoint'])
    if not (cp / 'params/_METADATA').is_file() or not (cp / '_CHECKPOINT_METADATA').is_file() or not (cp / 'assets').is_dir():
        return 'WAIT_CHECKPOINT', None
    if job.get('requires_verified_return', job.get('group') != 'IOQ'):
        receipt = read(job.get('verified_receipt', '/__missing_receipt'))
        if receipt.get('status') != 'PARAMS_ASSETS_PROMOTED' or receipt.get('checkpoint') != str(cp):
            return 'WAIT_VERIFIED_CHECKPOINT', None
    return 'PENDING', None


def higher_pending(job, host):
    states = [(area, other, *phase(directory, other)) for area, directory, other in entries()]
    ioq_active = sum(area == 'ioq_20261109' and status == 'RUNNING' and owner == host
                     for area, _, status, owner in states)
    return [other['name'] for area, other, status, _ in states
            if status == 'PENDING' and rank(other) < rank(job)
            and not (area == 'ioq_20261109' and ioq_active >= 2)]


def allow_new(job, host):
    return not external_assignment(job) and not higher_pending(job, host)
