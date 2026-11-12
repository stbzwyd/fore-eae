"""New-allocation policy only; immutable registries and live workers are retained."""
import json
import sys
from pathlib import Path

E = Path(__file__).resolve().parents[2]
OVERLAY = E / 'validation/coverage_20261109/DISPATCH_OVERLAY_20261110.json'
sys.path.insert(0, str(E/'eval/experiment_freeze_20261111'))
import experiment_policy as experiment_freeze


def read(path):
    try:
        return json.loads(Path(path).read_text())
    except FileNotFoundError:
        return {}


def external_assignment(job):
    assignment = read(OVERLAY).get('external_models', {}).get(job.get('model', job.get('case')))
    return assignment if assignment and assignment.get('status') in ('RESERVED_EXTERNAL', 'ASSIGNED_EXTERNAL') else None


def target_host(job, default=None):
    """Runtime paired placement only; immutable experiment descriptors stay unchanged."""
    if job.get('group') == 'HISTORICAL50_X100':
        overlay = read(E / 'validation/scaleup50_x100_20261112/PAIR_PLACEMENT.json')
        entry = overlay.get('jobs', {}).get(job.get('name'))
        if entry:
            return entry['assigned_host']
    if job.get('group') == 'HISTORICAL50':
        overlay = read(E / 'validation/scaleup50_reuse_20261110/PAIR_PLACEMENT_20261111.json')
        entry = overlay.get('tasks', {}).get(job.get('task'))
        if entry and job.get('name') in entry.get('jobs', []):
            return entry['assigned_host']
    if job.get('freeze_parent_job') == 'closed1110_nocf_20261110_bn_s42__core160_r0':
        overlay = read(E / 'validation/closed_loop_20261110/core160_parallel_20261111/PLACEMENT_OVERRIDE_20261111.json')
        entry = overlay.get('jobs', {}).get(job.get('name'))
        if entry:
            return entry['assigned_host']
    return job.get('assigned_host', default)


def rank(job):
    if job.get('group') == 'CORE_MAINREST':
        return -10
    # claude-results-readout-20261111: once verified, R1 bottleneck closure first.
    if job.get('model') == 'nocf_20261110_bn_s42':
        order = {'core160': -4, 'blank80': -3, 'hard3': -2, 'held160': -1}
        if job.get('panel') in order:
            return order[job['panel']]
    if job.get('group') in ('HISTORICAL50', 'HISTORICAL50_X100'):
        return 8.5
    if job.get('group') == 'SCALEUP50':
        return 10
    if job.get('group') == 'SELECTIVITY':
        return 9
    name = job['name']
    if name == 'curve4_20261109_bn_s42__core160_r0':
        return 0
    if job.get('group') == 'CLOSED_LOOP':
        return min(job['priority'][0], 8)
    if job.get('model', '').startswith('small8_') and job.get('panel') == 'core160':
        return 4
    if name == 'curveall_20261109_plain_s42__core160_r0':
        return 5
    if job.get('group') == 'IOQ' and (job.get('panel') == 'added8' or job.get('final_report_only')):
        return 6
    if job.get('model') == 'curveall_20261109_bn_s42':
        return 7
    return 8


def sort_key(job):
    return (rank(job), *job.get('priority', []))


def entries():
    for area in ('coverage_20261109', 'ioq_20261109', 'closed_loop_20261110', 'core_mainrest480_20261112', 'scaleup50_x100_20261112', 'scaleup50_reuse_20261110', 'selectivity_20261110'):
        directory = E / 'validation' / area
        active = directory / 'ACTIVE_MANIFEST.json'
        jobs = read(active if active.exists() else directory / 'MANIFEST.json').get('jobs', [])
        if area == 'ioq_20261109':
            jobs += read(directory / 'final_20261110/FINAL_MANIFEST.json').get('jobs', [])
        if area == 'closed_loop_20261110':
            # Execution shards of the same frozen 160 scenes, not new experiments.
            # Their actual job directories remain under closed_loop/jobs.
            jobs += read(directory / 'core160_parallel_20261111/MANIFEST.json').get('jobs', [])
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
    if not experiment_freeze.allows(job):
        return 'FROZEN_BY_USER', None
    if external_assignment(job):
        return 'RESERVED_EXTERNAL', None
    cp = Path(job['checkpoint'])
    if not (cp / 'params/_METADATA').is_file() or not (cp / '_CHECKPOINT_METADATA').is_file() or not (cp / 'assets').is_dir():
        return 'WAIT_CHECKPOINT', None
    if job.get('requires_verified_return', job.get('group') != 'IOQ'):
        receipt = read(job.get('verified_receipt', '/__missing_receipt'))
        if receipt.get('status') != 'PARAMS_ASSETS_PROMOTED' or receipt.get('checkpoint') != str(cp):
            return 'WAIT_VERIFIED_CHECKPOINT', None
    if job.get('group') == 'HISTORICAL50' and job.get('task') != 'adjust_bottle':
        first = read(E / 'validation/scaleup50_reuse_20261110/results' / job['model'] / 'adjust_bottle/episodes/adjust_bottle/episode000/result.json')
        if not (first.get('complete') and first.get('checkpoint') == job['checkpoint'] and first.get('execute_steps') == 50):
            return 'WAIT_FIRST_EPISODE', None
    return 'PENDING', None


def higher_pending(job, host):
    states = [(area, other, *phase(directory, other)) for area, directory, other in entries()]
    ioq_active = sum(area == 'ioq_20261109' and status == 'RUNNING' and owner == host
                     for area, _, status, owner in states)
    return [other['name'] for area, other, status, _ in states
            if status == 'PENDING' and rank(other) < rank(job)
            and target_host(other, host) == host
            and not (area == 'ioq_20261109' and ioq_active >= 2)]


def allow_new(job, host):
    return (experiment_freeze.allows(job) and target_host(job, host) == host
            and not external_assignment(job) and not higher_pending(job, host))
