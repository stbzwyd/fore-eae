"""Pre-launch placement only; existing old descriptors and host provenance stay intact."""
from collections import defaultdict
from protocol import BASE, OLD, W, atomic, freeze, read, sha


def main():
    assert not list((W / 'jobs').glob('*/attempt*/STARTED.json')), 'Placement freezes before first new launch'
    manifest = read(W / 'MANIFEST.json')
    baseline = read(BASE / 'summary.json')
    steps = defaultdict(list)
    for row in baseline['rows']:
        steps[row['task']].append(row['steps'])
    first20 = []
    for job in manifest['jobs']:
        if job['stage'] != 'first20':
            continue
        descriptor = read(job['descriptor'])
        old_summary = read(__import__('pathlib').Path(descriptor['reuse_first20']['out']) / 'summary.json')
        missing = max(0, 20 - old_summary.get('episodes', 0))
        first20.append(dict(job=job, missing=missing,
            estimated_steps=missing * sum(steps[job['task']]) / len(steps[job['task']])))
    jobs, detail = {}, []
    loads = {'a100-2': 0.0, 'a100-3': 0.0}
    grouped = defaultdict(list)
    for row in first20:
        grouped[row['job']['task']].append(row)
    for task, rows in sorted(grouped.items(), key=lambda item: -sum(r['estimated_steps'] for r in item[1])):
        missing = sum(r['missing'] for r in rows)
        host = min(loads, key=loads.get) if missing else rows[0]['job']['assigned_host']
        if missing:
            loads[host] += sum(r['estimated_steps'] for r in rows)
        for row in rows:
            jobs[row['job']['name']] = dict(assigned_host=host, stage='first20')
        detail.append(dict(task=task, stage='first20', missing_estimated_from_old_summary=missing, assigned_host=host))
    confirm_loads = {'a100-1': 0.0, 'a100-2': 0.0, 'a100-3': 0.0}
    for task in sorted(steps, key=lambda task: -sum(steps[task]) / len(steps[task])):
        host = min(confirm_loads, key=confirm_loads.get)
        confirm_loads[host] += 160 * sum(steps[task]) / len(steps[task])
        for job in manifest['jobs']:
            if job['stage'] == 'confirm80' and job['task'] == task:
                jobs[job['name']] = dict(assigned_host=host, stage='confirm80')
    assert len(jobs) == 200
    freeze(W / 'PAIR_PLACEMENT.json', dict(status='FROZEN_BEFORE_NEW_LAUNCH', jobs=jobs,
        manifest_sha256=sha(W / 'MANIFEST.json'), first20_priority_hosts=['a100-2', 'a100-3'],
        confirm80_estimated_step_load=confirm_loads, first20_gap_details=detail,
        policy='No main_rest changes; first20 gaps priority, confirm80 paired by task across three A100s; actual old20 hosts preserved',
        planning_measure='Historical B0 mean action count; scheduling weight only, not a policy outcome filter'))
    print(__import__('json').dumps(dict(first20_gap_estimate=sum(r['missing'] for r in first20),
        first20_load=loads, confirm80_load=confirm_loads)))


if __name__ == '__main__':
    main()
