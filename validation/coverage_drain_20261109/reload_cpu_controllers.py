"""One-shot reload of owned CPU controllers; never signal a GPU PID/group."""
import datetime as dt
import hashlib
import json
import os
from pathlib import Path
import signal
import socket
import subprocess
import sys
import time

E=Path('/data/yandong.wang/workspace/fore/v2/runs/20261020_eae')
SCRIPTS={str(E/p) for p in [
    'eval/unseen_e0_20261106/controller.py',
    'eval/p_continue_20261107/controller.py',
    'validation/scaleup_20261104/eval_queue.py',
    'eval/hard_pool_20261105/hard_queue.py',
    'eval/bn42_confirm_20261105/controller.py',
    'eval/bn42_continue_20261106/controller.py',
    'eval/blank_pcs_20261106/controller.py']}


def identity(pid):
    root=Path('/proc')/str(pid)
    stat=root.joinpath('stat').read_text().rsplit(')',1)[1].split()
    return dict(pid=int(pid),start_ticks=int(stat[19]),ppid=int(stat[1]),
                uid=root.stat().st_uid,argv=root.joinpath('cmdline').read_bytes().decode().split('\0')[:-1])


def controllers():
    rows=[]
    for folder in Path('/proc').iterdir():
        if not folder.name.isdigit():continue
        try:
            row=identity(int(folder.name))
            scripts=SCRIPTS.intersection(row['argv'])
            if row['uid']!=os.getuid() or len(scripts)!=1 or '--run' not in row['argv'] or '--supervise' in row['argv']:continue
            parent=identity(row['ppid']);script=next(iter(scripts))
            if parent['uid']!=os.getuid() or script not in parent['argv'] or '--supervise' not in parent['argv']:continue
            row['parent']=parent;rows.append(row)
        except (OSError,ValueError,IndexError):pass
    return rows


def gpu_pids():
    text=subprocess.check_output(['nvidia-smi','--query-compute-apps=pid','--format=csv,noheader,nounits'],text=True,timeout=20)
    return sorted({int(line.strip()) for line in text.splitlines() if line.strip().isdigit()})


def main():
    before=controllers();gpu_before=gpu_pids();sent=[]
    if '--apply' in sys.argv:
        for row in before:
            assert row['pid'] not in gpu_before, 'Refuse to signal GPU PID'
            current=identity(row['pid']);parent=identity(row['parent']['pid'])
            if current['start_ticks']!=row['start_ticks'] or current['argv']!=row['argv'] or parent['start_ticks']!=row['parent']['start_ticks']:
                raise RuntimeError('Identity changed; abort reload')
            os.kill(row['pid'],signal.SIGTERM)
            sent.append(dict(pid=row['pid'],start_ticks=row['start_ticks'],argv=row['argv']))
        time.sleep(25)
    result=dict(utc=dt.datetime.now(dt.timezone.utc).isoformat(),host=socket.gethostname(),
        action='CPU_CONTROLLER_SIGTERM_ONCE' if '--apply' in sys.argv else 'READ_ONLY',
        before=before,signalled=sent,after=controllers(),gpu_pids_before=gpu_before,
        gpu_pids_after=gpu_pids(),gpu_pids_signalled=[],process_groups_signalled=[],
        policy_sha256=hashlib.sha256((E/'validation/coverage_drain_20261109/POLICY.json').read_bytes()).hexdigest())
    print(json.dumps(result,ensure_ascii=False))


if __name__=='__main__':main()
