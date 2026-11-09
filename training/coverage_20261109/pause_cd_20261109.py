"""Pause only unstarted C/D work under existing claims, without process signals."""
import argparse
import datetime
import fcntl
import hashlib
import json
import os
from pathlib import Path
import socket

HERE = Path(__file__).resolve().parent
E = HERE.parents[1]
NAMES = ('qsweep_20261109_bn16_s42', 'qsweep_20261109_bn64_s42',
         'qlr3_20261109_bn32_s42', 'muon_20261109_bn32_s42')
STATUS = 'PAUSED_BY_USER_RESEARCH_FOCUS_20261109'
REASON = 'User narrowed the research scope: defer query-count, query-LR and Muon sweeps; retain A/B.'


def read(p):
    return json.loads(p.read_text()) if p.exists() else {}


def put(p, obj):
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_name(p.name + '.pause.' + str(os.getpid()))
    tmp.write_text(json.dumps(obj, indent=2, ensure_ascii=False) + '\n')
    tmp.replace(p)


def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest() if p.exists() else None


def pause_item(directory, name):
    directory.mkdir(parents=True, exist_ok=True)
    with (directory / 'job.lock').open('a') as handle:
        try:
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return dict(name=name, action='ALREADY_CLAIMED_PRESERVED', assigned=read(directory/'ASSIGNED.json'))
        terminal = read(directory/'TERMINAL.json')
        if terminal:
            return dict(name=name, action='ALREADY_PAUSED' if terminal.get('status') == STATUS else 'EXISTING_TERMINAL_PRESERVED', terminal=terminal)
        starts = list(directory.glob('jobs/*/STARTED.json')) + list(directory.glob('attempt*/STARTED.json'))
        assigned = read(directory/'ASSIGNED.json')
        if assigned or starts:
            return dict(name=name, action='ALREADY_STARTED_PRESERVED', assigned=assigned,
                        starts=[dict(path=str(p), value=read(p)) for p in starts])
        receipt = dict(status=STATUS, utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
                       job=name, reason=REASON, never_started=True, no_process_signals=True,
                       resume_requires_explicit_user_decision=True)
        put(directory/'TERMINAL.json', receipt)
        return dict(name=name, action='PAUSED', terminal=receipt)


def run(section):
    os.umask(0)
    utc = datetime.datetime.now(datetime.timezone.utc).isoformat()
    before = {x: digest(HERE/x) for x in ('PLACEMENT.json', 'PLACEMENT_H20_ACK.json')}
    if section == 'training':
        registry = read(HERE/'REGISTRY.json')
        ready = read(HERE/'READY_H20.json')
        assert {j['name'] for j in registry['jobs'] if j['group'] in ('C', 'D')} == set(NAMES)
        ab_before = [(j, ready.get('jobs', {}).get(j['name'])) for j in registry['jobs'] if j['group'] in ('A', 'B')]
        # Claims are also rechecked by every worker after taking this same lock.
        results = [pause_item(HERE/'runtime/jobs'/name, name) for name in NAMES]
        paused = {r['name'] for r in results if r['action'] in ('PAUSED', 'ALREADY_PAUSED')}
        for job in registry['jobs']:
            if job['name'] in paused:
                job.update(dispatch_status=STATUS, dispatch_paused=True, pause_reason=REASON)
        for name in paused:
            ready['jobs'][name].update(ready=False, status=STATUS, reason=REASON)
        put(HERE/'REGISTRY.json', registry)
        put(HERE/'READY_H20.json', ready)
        ab_after = [(j, ready.get('jobs', {}).get(j['name'])) for j in registry['jobs'] if j['group'] in ('A', 'B')]
        assert ab_before == ab_after
    else:
        W = E/'validation/coverage_20261109'
        jobs = read(W/'MANIFEST.json')['jobs']
        cd = [j for j in jobs if j['model'] in NAMES]
        assert len(cd) == 12 and all(j['group'] in ('C', 'D') for j in cd)
        results = [pause_item(W/'jobs'/j['name'], j['name']) for j in cd]
    after = {x: digest(HERE/x) for x in before}
    assert before == after, 'Cluster placement changed concurrently; no placement write performed by this script'
    receipt = dict(utc=utc, host=socket.gethostname(), section=section, status=STATUS,
                   results=results, placement_hashes_unchanged=before, process_signals=0,
                   ab_unchanged=True, old_results_preserved=True)
    out = E/'validation/coverage_focus_20261109'/f'{section}_{socket.gethostname()}_{utc.replace(":", "").replace("+", "_")}.json'
    put(out, receipt)
    receipt['receipt_path'] = str(out)
    print(json.dumps(receipt, ensure_ascii=False))


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--section', choices=('training', 'evaluation'), required=True)
    run(p.parse_args().section)
