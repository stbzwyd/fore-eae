"""Fake-clock checks for the existing queue; never creates or stops GPU work."""
import hashlib
import json
import tempfile
from pathlib import Path
from unittest import mock

import deadline as d


def main():
    jobs = list(d.scope()['jobs'].values())
    j = jobs[0]
    checks = []
    assert len(jobs) == 100
    assert d.allow_new(j, d.DEADLINE-0.001)
    assert not d.allow_new(j, d.DEADLINE)
    assert not d.allow_new(j, d.DEADLINE+100000)
    with mock.patch.object(d.time, 'time', return_value=d.DEADLINE):
        assert d.gate_state(j, {'status':'PENDING'})['status'] == 'STOPPED_BY_DEADLINE'
        assert d.gate_state(j, {'status':'RUNNING'})['scientific_failure'] is False
    checks.append('Fake clock: before allows, exact deadline and later/restart reject')
    assert not d.allow_new({**j, 'name':'unregistered_hist50_expansion'}, d.DEADLINE-1)
    assert not d.allow_new({**j, 'checkpoint':'other'}, d.DEADLINE-1)
    assert all(len(d.read(Path(x['descriptor']))['scene_panel']['scenes']) == 20 for x in jobs)
    with tempfile.TemporaryDirectory(dir=d.W/'deadline_20261111') as temporary:
        with mock.patch.object(d, 'W', Path(temporary)):
            d.atomic(d.W/'deadline_20261111/CLOSED.json', {'closed':True})
            assert not d.allow_new(j, d.DEADLINE-1)
    checks.append('Frozen exactly 100 x20 jobs; new names/checkpoints and persistent CLOSED deny')
    row = dict(pid=99999999, start_ticks=100, uid=1, argv=['owned'])
    with mock.patch.object(d, 'identity', return_value={**row,'start_ticks':101}), mock.patch.object(d.os, 'kill') as kill:
        assert not d.signal_exact(row, d.signal.SIGTERM)
        kill.assert_not_called()
    with mock.patch.object(d, 'identity', return_value=row), mock.patch.object(d.os, 'kill') as kill:
        assert d.signal_exact(row, d.signal.SIGTERM)
        kill.assert_called_once_with(row['pid'], d.signal.SIGTERM)
    with mock.patch.object(d, 'expired', return_value=False), mock.patch.object(d, 'stop_run') as stop:
        try:
            d.enforce('a100-1')
            raise AssertionError('Early enforce accepted')
        except AssertionError as exc:
            assert 'Never stop' in str(exc)
        stop.assert_not_called()
    checks.append('No stop before deadline; exact PID identity only, PID reuse rejected')
    test_rows = [dict(name=f'{m}_{t}',model=m,task=t,complete=(t=='both' or m=='expanded_plain'),
        episodes=(20 if t=='both' or m=='expanded_plain' else 19),successes=12 if m=='expanded_plain' else 14)
        for m in ('expanded_plain','expanded_bn') for t in ('both','partial')]
    with mock.patch.object(d, 'result_snapshot', side_effect=lambda x:x):
        report = d.cutoff_report(test_rows)
    assert report['task_count']==1 and report['paired_complete_tasks']==['both']
    assert report['paired']['expanded_plain']['episodes']==20 and report['difference_bn_minus_plain_pp']==10
    checks.append('Pair by complete 20-scene task intersection; 19-scene partial excluded and retained')
    receipt = dict(status='PASS', utc=d.utc(), checks=checks, gpu_work_started=False, signals_sent=False,
        deadline_utc=d.DEADLINE_UTC, source_sha256={p.name:hashlib.sha256(p.read_bytes()).hexdigest()
        for p in [d.H/'deadline.py', d.H/'controller.py', d.H/'launch_job.py', Path(__file__),d.SCOPE]})
    d.atomic(d.W/'deadline_20261111/CPU_ACCEPTANCE.json',receipt)
    print(json.dumps(receipt))


if __name__=='__main__':
    main()
