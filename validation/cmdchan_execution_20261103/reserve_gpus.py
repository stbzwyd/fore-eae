"""Hold existing eval admission locks while approved cmdchan jobs initialize.

Run inside a100ns so locks are the exact same inodes used by the eval controller.
No GPU allocation, process signals, or controller changes are performed.
"""
import datetime
import fcntl
import json
import os
from pathlib import Path
import socket
import time

SOURCE = Path('/data/yandong.wang/workspace/fore/v2/runs/20261020_eae')
SHARED = Path('/data/yandong_claude_xfer/fore_eae')
RUN = SHARED/'validation/cmdchan_execution_20261103'
OUT = RUN/'gpu_reservation'


def now(): return datetime.datetime.now(datetime.timezone.utc).isoformat()


def read(path):
    try: return json.loads(path.read_text())
    except (FileNotFoundError, json.JSONDecodeError): return {}


def write(name, data):
    p = OUT/name
    q = p.with_name(p.name+f'.{os.getpid()}.tmp')
    q.write_text(json.dumps(data, indent=2)+'\n')
    q.replace(p)


def identity(pid):
    try:
        stat = Path(f'/proc/{pid}/stat').read_text().split(') ', 1)[1].split()
        return dict(pid=pid, start_ticks=int(stat[19]), state=stat[0])
    except (FileNotFoundError, ProcessLookupError): return None


def alive(owner):
    current = identity(owner.get('pid', -1))
    return bool(current and current['state'] != 'Z' and
                current['start_ticks'] == owner.get('start_ticks'))


def children_alive():
    live = []
    for pointer in (RUN/'jobs').glob('*/CURRENT.json'):
        value = read(pointer)
        if not value.get('job'): continue
        job = Path(value['job'])
        if (job/'EXIT.json').exists(): continue
        for name in ('TRAINER_PID.json', 'RUNNER.json'):
            owner = read(job/name)
            if alive(owner): live.append(dict(job=str(job), owner=owner))
    return live


def main():
    if socket.gethostname() != 'dsw-256313-7c5577578f-l44qk':
        raise RuntimeError('H20-4 only')
    OUT.mkdir(parents=True, exist_ok=True)
    guard = (OUT/'owner.lock').open('a')
    fcntl.flock(guard, fcntl.LOCK_EX|fcntl.LOCK_NB)
    held = {}
    try:
        while True:
            state = read(RUN/'STATE.json')
            children = children_alive()
            if state.get('status') in ('COMPLETE', 'FAILED') and not children:
                write('STATE.json', dict(status='RELEASED', utc=now(),
                      queue_status=state['status'], owner=identity(os.getpid()),
                      held_cards=[], reason='Queue terminal and no child remains alive'))
                return
            passed = read(RUN/'SMOKES_PASSED.json')
            # Reserve fallback capacity until its need is known. In parallel
            # mode eval cards1–3 are released as soon as smoke passes.
            wanted = {0, 4, 5, 6, 7} if passed.get('parallel') is True else set(range(8))
            for card in set(held)-wanted:
                for handle in held.pop(card): handle.close()
            waiting = []
            for card in sorted(wanted-set(held)):
                handles = []
                try:
                    for folder in (SOURCE/'validation', SOURCE/'validation/recovery_20261026'):
                        folder.mkdir(parents=True, exist_ok=True)
                        handle = (folder/f'gpu{card}.lock').open('a')
                        handles.append(handle)
                        fcntl.flock(handle, fcntl.LOCK_EX|fcntl.LOCK_NB)
                    held[card] = handles
                except BlockingIOError:
                    waiting.append(card)
                    for handle in handles: handle.close()
            locks = []
            for card, handles in held.items():
                for handle in handles:
                    st = os.fstat(handle.fileno())
                    locks.append(dict(card=card, path=handle.name, device=st.st_dev,
                                      inode=st.st_ino))
            write('STATE.json', dict(status='RESERVED' if not waiting else 'WAIT_EXISTING_LOCKS',
                  utc=now(), owner=identity(os.getpid()), requested_cards=sorted(wanted),
                  held_cards=sorted(held), waiting_cards=waiting, locks=locks,
                  queue_status=state.get('status'), children_alive=children,
                  policy='all8 until shared4 smoke passes; then0,4,5,6,7; all8 for8card fallback'))
            time.sleep(5)
    finally:
        for handles in held.values():
            for handle in handles: handle.close()


if __name__ == '__main__': main()
