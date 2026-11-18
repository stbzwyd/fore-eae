"""Drain the six running legacy block cells and retire only the idle prior dispatcher."""
import os
import signal
import socket
from pathlib import Path
import sys

BASE = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(BASE / 'eval' / 'reorder_closedloop_20261117'))
from reorder_common import W, PRIOR, read, atomic, now

def main():
    assert socket.gethostname() == 'deepx-a100-40g-2'
    dest = BASE / 'validation/semantic_step_gate_20261118'
    done = dest / 'LEGACY_DRAIN.json'
    if read(done).get('stopped_idle_dispatch'):
        return
    old = read(PRIOR / 'STATUS.json')
    assert old['status'] == 'WAIT_REORDER' and not old['running'], old
    pid = int(old['pid'])
    proc = Path('/proc') / str(pid)
    expected = str(BASE / 'eval/stepcmd_closedloop_20261117/priority_controller.py').encode()
    assert proc.stat().st_uid == os.getuid() and expected in (proc/'cmdline').read_bytes().split(b'\0')
    current = read(W/'STATUS.json')
    assert current['stage'] == 'reorder_feasibility' and not current['pending'], current
    allowed = {m+'__'+t for m in ('B0','expanded_plain','expanded_bn') for t in ('stack_blocks_three','blocks_ranking_rgb')}
    assert set(current['running']).issubset(allowed)
    # The legacy controller checks STOP_REQUEST only between stages, never inside its active stage.
    if not (W/'STOP_REQUEST.json').exists():
        atomic(W/'STOP_REQUEST.json',dict(utc=now(),intent='finish current six legacy cells; decline subsequent legacy stages',source='claude-semantic-step-gate-20261118'))
    os.kill(pid, signal.SIGTERM)
    atomic(done,dict(utc=now(),host=socket.gethostname(),stopped_idle_dispatch=pid,groups_draining=current['running'],running_workers_signalled=0))
if __name__ == '__main__':
    main()
