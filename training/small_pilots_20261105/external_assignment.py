"""Explicit cross-cluster assignment; completion always comes from real receipts."""
import json
import os
from pathlib import Path
import datetime


def read(path):
    try:
        return json.loads(Path(path).read_text())
    except FileNotFoundError:
        return {}


def atomic(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + '.' + str(os.getpid()) + '.tmp')
    temporary.write_text(json.dumps(value, indent=2) + '\n')
    temporary.replace(path)


def assignment(work, arm):
    value = read(Path(work) / 'external_assignments' / (arm + '.json'))
    return value if value.get('status') == 'ASSIGNED_EXTERNAL' else {}


def assigned_elsewhere(work, arm, host):
    value = assignment(work, arm)
    return bool(value and value.get('assigned_host') != host)


def sync_results(work, names):
    """Release later independent training on completion; wait for transfer to eval."""
    work = Path(work)
    for arm, name in names.items():
        target = assignment(work, arm)
        if not target:
            continue
        result_path = work / 'external_results' / (arm + '.json')
        result = read(result_path)
        status = result.get('status')
        source = result.get('source_terminal', {})
        if status not in ('COMPLETE', 'FAILED') or source.get('status') != status:
            continue
        if result.get('source_host') != target.get('assigned_host'):
            continue
        terminal = work / 'arms' / arm / 'TERMINAL.json'
        if not terminal.exists():
            atomic(terminal, dict(status=status, arm=arm, host=result['source_host'],
                external=True, source_terminal=source, source_receipt=str(result_path),
                utc=result.get('utc', datetime.datetime.now(datetime.timezone.utc).isoformat())))
        if status != 'COMPLETE' or not result.get('checkpoint_ready'):
            continue
        checkpoint = Path(result.get('checkpoint', '/missing_external_checkpoint'))
        if not checkpoint.resolve().is_relative_to(work.parents[2].resolve()):
            continue
        if not all((checkpoint / part).exists() for part in ('_CHECKPOINT_METADATA', 'params/_METADATA')):
            continue
        event = work / 'eval_requests' / (arm + '.json')
        if not event.exists():
            atomic(event, dict(status='EVAL_READY', arm=arm, checkpoint=str(checkpoint),
                name=name, training_seed=42, total_updates=5000, stage_updates=4000,
                host=result['source_host'], service='smallpilot_weighted',
                source_receipt=str(result_path),
                utc=datetime.datetime.now(datetime.timezone.utc).isoformat()))
