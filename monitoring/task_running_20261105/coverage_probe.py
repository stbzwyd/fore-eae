"""Read-only coverage batch probe, safe to send with the existing SSH probe.

CURRENT is a node-authored heartbeat. STEP is the optimizer update receipt.
Neither a worker assignment nor controller liveness is treated as a train step.
"""
import datetime as dt
import json
from pathlib import Path

REL = Path('training/coverage_20261109')
STAGES = ('smoke50', 's1', 'main')


def read(path):
    try:
        return json.loads(Path(path).read_text())
    except (OSError, ValueError, TypeError):
        return {}


def timestamp(value):
    try:
        return dt.datetime.fromisoformat(value).timestamp()
    except (ValueError, TypeError):
        return 0


def matching_metrics(roots, name, stage, started, rel=REL):
    pattern = name + '_s1_smoke50_*' if stage == 'smoke50' else name + ('_s1' if stage == 's1' else '')
    candidates = []
    for root in roots:
        for directory in (Path(root)/rel/'runtime/metrics').glob(pattern):
            metric = read(directory/'STEP.json')
            # A previous attempt's metric must never become this attempt's step.
            if timestamp(metric.get('utc')) >= timestamp(started) and metric.get('step') is not None:
                candidates.append((timestamp(metric.get('utc')), directory, metric))
    if not candidates:
        return {}
    _, directory, value = max(candidates, key=lambda row: row[0])
    return dict(value, source=str(directory/'STEP.json'))


def current_gpu_indices(current, trainer):
    """Match this trainer's PID to the same node's nvidia-smi snapshot."""
    pid = str((trainer or {}).get('pid', ''))
    uuids = set()
    for line in current.get('compute_apps', '').splitlines():
        values = [v.strip() for v in line.split(',')]
        if len(values) == 2 and (trainer is None or (pid and values[0] == pid)):
            uuids.add(values[1])
    return sorted(int(index) for index, card in current.get('cards', {}).items()
                  if isinstance(card, (list, tuple)) and len(card) >= 2 and card[1] in uuids)


def collect(root, shared=None, canonical=None, rel=REL):
    rel = Path(rel)
    roots = list(dict.fromkeys(Path(p) for p in (canonical, root, shared) if p))
    registered = {}
    for base in roots:
        for job in read(base/rel/'REGISTRY.json').get('jobs', []):
            registered[job['name']] = job
    result = {'observed_utc': dt.datetime.now(dt.timezone.utc).isoformat(),
              'registered_count': len(registered), 'jobs': [], 'nodes': []}
    nodes = {}
    for base in roots:
        for path in (base/rel/'runtime/nodes').glob('*/CURRENT.json'):
            node = read(path)
            key = node.get('host', path.parent.name)
            if timestamp(node.get('utc')) >= timestamp(nodes.get(key, {}).get('utc')):
                nodes[key] = node
    result['nodes'] = list(nodes.values())
    for name, job in registered.items():
        if job.get('dispatch_paused'):
            result['jobs'].append(dict(job, status='PAUSED', source='REGISTRY.json'))
            continue
        options = []
        for base in roots:
            directory = base/rel/'runtime/jobs'/name
            assigned = read(directory/'ASSIGNED.json')
            current = read(directory/'CURRENT.json')
            terminal = read(directory/'TERMINAL.json')
            if assigned or current or terminal:
                stamp = max(timestamp(x.get('utc')) for x in (assigned, current, terminal))
                options.append((stamp, directory, assigned, current, terminal))
        if not options:
            result['jobs'].append(dict(job, status='QUEUED', source='REGISTRY.json'))
            continue
        _, directory, assigned, current, terminal = max(options, key=lambda row: row[0])
        row = dict(job, host=assigned.get('host') or terminal.get('host'),
                   gpus=assigned.get('gpus', []), assigned_utc=assigned.get('utc'),
                   heartbeat_utc=current.get('utc'), phase=current.get('phase'),
                   source=str(directory), stage='', status='ASSIGNED')
        if terminal:
            result['jobs'].append(dict(row, status=terminal.get('status', 'UNKNOWN'),
                terminal_utc=terminal.get('utc'), error=terminal.get('error', '')))
            continue
        if str(row.get('host', '')).startswith('external:'):
            result['jobs'].append(dict(row, status='WAIT_EXTERNAL', gpus=[]))
            continue
        completed = []
        for stage in STAGES:
            stage_dir = directory/'jobs'/stage
            finished = read(stage_dir/'TERMINAL.json')
            if finished.get('status') == 'COMPLETE':
                completed.append(stage)
                continue
            started = read(stage_dir/'STARTED.json')
            trainer = read(stage_dir/'TRAINER_PID.json')
            exit_value = read(stage_dir/'EXIT.json')
            row.update(stage=stage, total={'smoke50': 50, 's1': 1000, 'main': 9000}[stage],
                completed_stages=completed, started_utc=started.get('started_utc'),
                trainer_pid=trainer.get('pid'), gpu_verified_indices=current_gpu_indices(current, trainer),
                allocated_active_gpu_indices=[gpu for gpu in current_gpu_indices(current, None)
                                              if gpu in assigned.get('gpus', [])],
                current_child=current.get('child'), started_runner=started.get('owner'),
                metrics=matching_metrics(roots, name, stage, started.get('started_utc'), rel) if started else {})
            if finished.get('status') == 'FAILED' or exit_value.get('returncode', 0) != 0:
                row.update(status='FAILED', error='训练阶段退出：'+str(exit_value.get('returncode', finished.get('exit_code'))))
            elif exit_value:
                row.update(status='TRANSITION', error='本阶段已退出，等待下一阶段')
            elif started:
                row.update(status='STARTED')
            else:
                row.update(status='TRANSITION' if completed else 'ASSIGNED')
            break
        else:
            row.update(status='COMPLETE')
        result['jobs'].append(row)
    return result
