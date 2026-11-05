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
            result['pool_requests'].append(row)
        result['downloads'] = read(CANONICAL/'transfers/public_models_20261105/STATE.json')
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--root', required=True)
    parser.add_argument('--area', required=True)
    parser.add_argument('--host', required=True)
    args = parser.parse_args()
    print(json.dumps(collect(args.root, args.area, args.host), ensure_ascii=False))
