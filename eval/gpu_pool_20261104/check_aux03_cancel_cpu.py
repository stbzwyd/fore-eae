"""Cancellation must suppress future AUX03 work while preserving live evidence."""
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
import json
import h20_dispatch as d

with TemporaryDirectory(prefix='aux03_cancel_', dir=Path(__file__).resolve().parent/'cpu_checks') as tmp:
    root = Path(tmp)
    (root/'CANCEL_NEW_JOBS.json').write_text(json.dumps(dict(model_groups=['obj14_aux03_9000'])))
    jobs = [dict(name=name, model_group=group) for name, group in
            [('done', 'obj14_aux03_9000'), ('live', 'obj14_aux03_9000'),
             ('future', 'obj14_aux03_9000'), ('retry', 'obj14_aux03_9000'), ('other', 'fm42')]]
    states = {'done': dict(status='COMPLETE', summary={'kept': True}),
              'live': dict(status='RUNNING', runner={'pid': 123}),
              'retry': dict(status='RETRY_PENDING', attempt=0, error='retained failure')}
    with patch.object(d, 'CRAFT', root):
        d.apply_craft_cancellations(jobs, states)
        high, ordinary = d.select_craft(jobs, states, is_ready=lambda _: True)
        assert [j['name'] for j in ordinary] == ['other']
        assert states['done'] == dict(status='COMPLETE', summary={'kept': True})
        assert states['live'] == dict(status='RUNNING', runner={'pid': 123})
        assert states['future']['status'] == states['retry']['status'] == 'CANCELLED_BY_USER'
        assert states['retry']['error'] == 'retained failure'
        # The normal handoff may register E1 later; policy still rejects it.
        later = dict(name='later_e1', model_group='obj14_aux03_9000')
        assert d.select_craft([later], {}, is_ready=lambda _: True) == ([], [])
print(json.dumps(dict(status='PASS', preserves_completed=True, preserves_running=True,
    blocks_future_registration=True, blocks_retry=True, other_model_eligible=True,
    gpu_started=False, process_signalled=False)))
