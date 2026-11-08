"""Read native evaluation progress and shared H20 pool state, never start jobs."""
import argparse
import datetime as dt
import json
from pathlib import Path

CANONICAL = Path('/data/yandong.wang/workspace/fore/v2/runs/20261020_eae')
SHARED = Path('/data/yandong.wang/workspace/fore/h20_shared_20261104')


def read(path):
    try:
        return json.loads(Path(path).read_text())
    except (OSError, ValueError):
        return {}


def alive(who):
    try:
        fields = Path('/proc', str(who['pid']), 'stat').read_text().rsplit(')', 1)[1].split()
        return fields[0] != 'Z' and int(fields[19]) == who.get('ticks', who.get('start_ticks'))
    except (OSError, KeyError):
        return False


def downloads(root):
    result = {'models': {}}
    for name in ('public_models_20261105', 'starvla_public_20261105'):
        state = read(Path(root)/'transfers'/name/'STATE.json')
        for key, model in state.get('models', {}).items():
            result['models'][key] = dict(model, observed_utc=state.get('utc'))
    return result


def download_cancellations(root):
    directory = Path(root)/'transfers/starvla_public_20261105'
    receipt = read(directory/'H20_CANCELLED_BY_USER.json')
    if receipt.get('user_cancelled_extra_models') is not True:
        return {}
    names = set(receipt.get('download_state', {}).get('models', {}))
    state = read(directory/'STATE.json')
    if state.get('status') == 'CANCELLED_BY_USER':
        names.update(state.get('models', {}))
    return {'h20': sorted(names)}


def shared_pilots(shared):
    """Node-authored liveness works across hosts; never inspect remote /proc."""
    runtime = Path(shared)/'training/small_pilots_20261105/runtime_h20'
    rows = []
    for path in sorted((runtime/'nodes').glob('h20-*/CURRENT.json')):
        value = read(path)
        if not value:
            continue
        row = {key: value.get(key) for key in
               ('phase', 'utc', 'host', 'arm', 'stage', 'gpus', 'child_alive', 'step', 'total', 'external_assignments')}
        row['host'] = row['host'] or path.parent.name
        arm, stage = row['arm'], row['stage']
        if arm and stage and '/' not in arm and '/' not in stage:
            directory = runtime/'arms'/arm/'jobs'/stage
            metric = read(directory/'STEP.json')
            row['step'] = metric.get('step', row['step'])
            row['started_utc'] = read(directory/'STARTED.json').get('started_utc')
        rows.append(row)
    return rows


def shared_blind_prompt(shared, host):
    root = Path(shared)/'eval/blind_prompt_20261105'
    current = read(root/'runtime/CURRENT.json')
    result = {key: current.get(key) for key in ('phase', 'utc', 'machine')}
    registry = read(root/'REGISTRY_READY.json')
    lookup = {job['name']: job for job in registry.get('jobs', [])}
    result['jobs'] = []
    for name, value in current.get('jobs', {}).items():
        if value.get('status') != 'RUNNING':
            continue
        job = lookup.get(name, {})
        out = value.get('actual_out') or job.get('out')
        summary = read(Path(out)/'summary.json') if out else {}
        result['jobs'].append(dict(name=name, model=job.get('model'), condition=job.get('condition'),
            gpu=value.get('gpu'), status=value.get('status'), started_utc=value.get('started_utc'),
            runner_alive=alive(value.get('runner') or {}) if current.get('machine') == host else None,
            progress={key: summary.get(key) for key in ('complete', 'episodes', 'expected')}))
    return result


def shared_hard_pool(shared, work=None):
    work = Path(work) if work is not None else Path(shared)/'validation/hard8_20261104_h20/elastic_20261105'
    manifest = read(work/'MANIFEST.json')
    lookup = {j['name']: j for j in manifest.get('jobs', [])}
    result = dict(ready=read(work/'READY_PENDING.json'), focus=read(work/'DISPATCH_FOCUS.json'), nodes=[], jobs=[])
    for path in sorted((work/'nodes').glob('*/CURRENT.json')):
        value = read(path)
        result['nodes'].append({k:value.get(k) for k in ('host','utc','phase')})
        for name, rec in value.get('jobs', {}).items():
            if rec.get('status') != 'RUNNING' or rec.get('machine') != value.get('host'):
                continue
            job = lookup.get(name, {})
            summary = read(Path(job['out'])/'summary.json') if job.get('out') else {}
            result['jobs'].append(dict(rec, name=name, host=value.get('host'), utc=value.get('utc'),
                kind=job.get('kind'), progress={k:summary.get(k) for k in ('episodes','expected','complete')}))
    return result


def feasibility_progress(shared, request):
    """Read the actual expert worker; ALLOCATED alone carries no progress."""
    name = request.get('name', '')
    campaign = {'early': 'scaleup_20261104_early_h20', 'hard': 'hard8_20261104_h20'}.get(
        request.get('component'))
    if not name.startswith('feasible_') or not campaign:
        return {}
    task = name.removeprefix('feasible_')
    root = Path(shared)/'validation'/campaign
    job = root/'runtime/jobs'/name
    active = []
    starts = sorted(job.glob('attempt*/STARTED.json'))
    for path in starts:
        if not (path.parent/'EXIT.json').exists() and alive(read(path).get('owner', {})):
            active.append(path)
    out = root/'cf_feasibility'
    worker = read(out/f'worker_{task}.json')
    done = sum(read(path).get('complete') is True
               for path in (out/task).glob('episode*/result.json'))
    stamp = worker.get('time')
    return dict(task=task, episodes=done, expected=20,
                current_episode=worker.get('episode'), step=worker.get('step'),
                variant=worker.get('variant'), runner_alive=bool(active),
                complete=worker.get('phase') == 'complete' or done == 20,
                heartbeat_utc=dt.datetime.fromtimestamp(stamp, dt.timezone.utc).isoformat()
                if isinstance(stamp, (int, float)) else None,
                source=str(out/f'worker_{task}.json'))


def collect(root, area, host):
    root = Path(root)
    def physical(value):
        value = str(value)
        old = str(CANONICAL)
        if root != CANONICAL and (value == old or value.startswith(old+'/')):
            return Path(str(root)+value[len(old):])
        return Path(value)
    area = root/area
    state = read(area/'runtime/state.json')
    registry = read(area/'REGISTRY.json') or read(area/'REGISTRY_R4.json')
    lookup = {job['name']: job for job in registry.get('jobs', [])}
    jobs = []
    for name, item in state.get('jobs', {}).items():
        if item.get('status') != 'RUNNING':
            continue
        job = lookup.get(name, {})
        if item.get('attempt_dir'):
            job = dict(job, **read(physical(item['attempt_dir'])/'job.json'))
        out = physical(job.get('out', root/'eval/results'/item.get('actual_name', name)))
        summary = read(out/'summary.json')
        jobs.append(dict(name=name, status=item.get('status'), gpu=item.get('gpu'),
            started_utc=item.get('started_utc'), runner_alive=alive(item.get('runner') or {}),
            runner_pid=(item.get('runner') or {}).get('pid'), out=str(out), kind=job.get('kind'),
            model_group=job.get('model_group'), batch_id=job.get('batch_id'),
            progress={key: summary.get(key) for key in ('complete', 'episodes', 'expected', 'time')},
            summary_mtime_utc=dt.datetime.fromtimestamp((out/'summary.json').stat().st_mtime,
                dt.timezone.utc).isoformat() if (out/'summary.json').exists() else None))
    result = dict(host=host, observed_utc=dt.datetime.now(dt.timezone.utc).isoformat(),
                  source=str(area), heartbeat_utc=state.get('heartbeat_utc'), jobs=jobs)
    if host == 'h20-4':
        result['campaigns'] = {}
        for kind, rel in [('early', 'validation/scaleup_20261104_early_h20'),
                          ('hard', 'validation/hard8_20261104_h20')]:
            current = read(SHARED/rel/'runtime/CURRENT.json')
            result['campaigns'][kind] = {key: current.get(key) for key in
                ('phase', 'utc', 'stage', 'queued', 'lanes')}
        result['pool_requests'] = []
        for path in (SHARED/'validation/gpu_pool_20261104/nodes').glob('h20-*/requests/*.json'):
            value = read(path)
            if value.get('phase') not in ('ALLOCATED', 'ADOPTING'):
                continue
            row = {key: value.get(key) for key in
                ('host_key', 'component', 'name', 'phase', 'gpu', 'utc', 'owner', 'scene')}
            row['owner_alive_on_h204'] = alive(value.get('owner', {})) if row['host_key'] == host else None
            if row['host_key'] == host:
                row['progress'] = feasibility_progress(SHARED, row)
                if (row['progress'].get('complete') and
                        row['owner_alive_on_h204'] is False and
                        not row['progress'].get('runner_alive')):
                    continue  # Finished worker, stale CPU request retained on disk.
            result['pool_requests'].append(row)
        result['downloads'] = downloads(CANONICAL)
        result['pilots'] = shared_pilots(SHARED)
        result['blind_prompt'] = shared_blind_prompt(SHARED, host)
        result['hard_pool'] = shared_hard_pool(SHARED)
        result['blank_pcs'] = shared_hard_pool(SHARED, SHARED/'validation/blank_pcs_20261106')
        result['idle_fill'] = shared_hard_pool(SHARED, SHARED/'validation/idle_fill_20261108/h20')
        result['idle_fill2'] = shared_hard_pool(SHARED, SHARED/'validation/idle_fill_20261108/h20_2')
        result['scene_backfill'] = [read(p) for p in (SHARED/'validation/h20_scene_backfill_20261106/nodes').glob('*/CURRENT.json')]
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--root', required=True)
    parser.add_argument('--area', required=True)
    parser.add_argument('--host', required=True)
    args = parser.parse_args()
    print(json.dumps(collect(args.root, args.area, args.host), ensure_ascii=False))
