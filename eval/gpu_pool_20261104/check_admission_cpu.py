"""Night boundaries and timezone checks; does not allocate GPUs."""
import datetime as dt
import json

import admission as a

policy = dict(a.DEFAULT)
cases = [("2026-11-05T07:59:59+08:00", True),
         ("2026-11-05T08:00:00+08:00", False),
         ("2026-11-05T21:59:59+08:00", False),
         ("2026-11-05T22:00:00+08:00", True),
         ("2026-11-06T00:00:00+08:00", True),
         ("2026-11-05T00:00:00+00:00", False),
         ("2026-11-05T14:00:00+00:00", True)]
for stamp, expected in cases:
    assert a.decision(dt.datetime.fromisoformat(stamp), policy=policy)["allowed"] is expected, stamp
day = a.decision(dt.datetime.fromisoformat("2026-11-05T10:00:00+08:00"), policy=policy)
assert day["next_open_beijing"] == "2026-11-05T22:00:00+08:00"
assert day["seconds_until_open"] == 12 * 3600
assert not a.decision(policy={"timezone": "UTC", "start": "22:00", "end": "08:00"})["allowed"]
assert not a.decision(policy={"start": "08:00", "end": "08:00"})["allowed"]
mixed = json.loads(a.POLICY_PATH.read_text())
for host in a.HOSTS:
    assert a.decision(dt.datetime.fromisoformat("2026-11-05T12:00:00+08:00"), policy=mixed,
                      host_key=host)['allowed'] is (host in {'a100-2', 'a100-3', 'h20-4'})
    assert a.decision(dt.datetime.fromisoformat("2026-11-05T23:00:00+08:00"), policy=mixed,
                      host_key=host)['allowed']
paused = dict(mixed, host_modes=dict(mixed['host_modes'], **{'a100-3':'paused'}))
assert not a.decision(policy=paused, host_key='a100-3')['allowed']
assert not a.decision(dt.datetime.fromisoformat("2026-11-05T12:00:00+08:00"),
                      policy=mixed, host_key='unknown')['allowed']
temporary = dict(mixed, temporary_windows={'h20-1':dict(start='2026-11-05T17:00:00+08:00', end='2026-11-05T22:00:00+08:00')})
for stamp, expected in [('2026-11-05T16:59:59+08:00', False), ('2026-11-05T17:00:00+08:00', True), ('2026-11-06T12:00:00+08:00', False)]:
    assert a.decision(dt.datetime.fromisoformat(stamp), policy=temporary, host_key='h20-1')['allowed'] is expected
assert not a.decision(dt.datetime.fromisoformat('2026-11-05T18:00:00+08:00'), policy=temporary, host_key='h20-2')['allowed']
print(json.dumps(dict(status="PASS", temporary_window_cases=4, boundary_cases=len(cases), timezone="Asia/Shanghai",
                     per_host_day_and_night_cases=14, pause_and_unknown_host=True,
                     invalid_config_denies_new_work=True, gpu_jobs_started=0), indent=2))
