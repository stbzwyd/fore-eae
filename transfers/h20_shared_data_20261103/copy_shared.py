"""Copy the three approved H20-3 datasets to shared /data, without replacement.

No GPU imports. Committed files are never overwritten. An interrupted file is
resumed only after its partial prefix matches the unchanged source. All scripts,
logs, temporary bytes and receipts live on shared /data.
"""
import argparse
import datetime as dt
import fcntl
import hashlib
import json
import os
from pathlib import Path
import shutil
import socket
import stat
import subprocess
import sys
import threading
import time
import traceback

SOURCE = Path('/home/yandong.wang/a100root/data/yandong.wang/workspace/fore/v2/runs/20261020_eae/training')
TARGET = Path('/data/yandong_claude_xfer/fore_eae/training')
RUN = Path('/data/yandong_claude_xfer/fore_eae/transfers/h20_shared_data_20261103')
ITEMS = ('cf_demos/dev8_ep0_29_plus_motion_20261026',
         'h20_public_base_20261026/lerobot',
         'h20_public_base_20261026/hf_datasets_cache',
         'h20_public_base_20261026/BASE_DATA_READY.json')
CF_SHA = {
    'segments.json': '48de59434c61ce577369afbe3c626789acc054e7b58b73541228b7b52dbb5a28',
    'state.npy': 'c8bae923b6cf6573cf2b9b9b89c0990a4fe7c4ed206d650ee006e2484007123a',
}
BLOCK = 32 * 1024**2


def now(): return dt.datetime.now(dt.timezone.utc).isoformat()


def atomic(path, value):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + '.' + str(os.getpid()) + '.tmp')
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n')
    os.replace(tmp, path)


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        while data := stream.read(BLOCK): h.update(data)
    return h.hexdigest()


def inventory(path):
    files = size = links = directories = 0
    if path.is_file():
        return dict(files=1, file_bytes=path.stat().st_size, symlinks=0, directories=0)
    for root, dirs, names in os.walk(path, followlinks=False):
        directories += 1
        for name in dirs + names:
            p = Path(root) / name
            if p.is_symlink(): links += 1
            elif p.is_file(): files += 1; size += p.stat().st_size
    return dict(files=files, file_bytes=size, symlinks=links, directories=directories)


def du_bytes(path):
    r = subprocess.run(['du', '-sb', str(path)], capture_output=True, text=True, check=True)
    return int(r.stdout.split()[0])


def run():
    RUN.mkdir(parents=True, exist_ok=True)
    lock = (RUN/'copy.lock').open('a'); fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    if socket.gethostname() != 'dsw-256310-866b558db4-kvnfm':
        raise RuntimeError('The source must be H20-3')
    os.nice(10)
    state = dict(status='INVENTORY', pid=os.getpid(), host=socket.gethostname(), started_utc=now(),
                 source=str(SOURCE), destination=str(TARGET), copied_files=0, copied_bytes=0,
                 skipped_files=0, completed=[], source_inventory={}, current_file=None,
                 gpu_used=False, source_preserved=True, overwrite=False)
    stopped = threading.Event()
    def heartbeat():
        while not stopped.is_set():
            atomic(RUN/'STATE.json', dict(state, heartbeat_utc=now()))
            stopped.wait(10)
    thread = threading.Thread(target=heartbeat, daemon=True); thread.start()
    journal = (RUN/'COPIED_FILES.jsonl').open('a', buffering=1)
    def record(value): journal.write(json.dumps(dict(value, utc=now()))+'\n')
    def copy_file(src, dst):
        rel = src.relative_to(SOURCE); state.update(current_file=str(rel), current_file_bytes=src.lstat().st_size)
        dst.parent.mkdir(parents=True, exist_ok=True)
        if src.is_symlink():
            target = os.readlink(src)
            if dst.exists() or dst.is_symlink():
                if not dst.is_symlink() or os.readlink(dst) != target: raise RuntimeError('CONFLICT '+str(dst))
                state['skipped_files'] += 1; return
            os.symlink(target, dst); record(dict(path=str(rel), symlink=target)); return
        before = src.stat(); identity = [before.st_size, before.st_mtime_ns]
        if dst.exists() or dst.is_symlink():
            state['status'] = 'CHECK_EXISTING'
            if dst.is_symlink() or not dst.is_file() or dst.stat().st_size != before.st_size:
                raise RuntimeError('CONFLICT '+str(dst))
            digest = sha(src)
            if sha(dst) != digest: raise RuntimeError('CONFLICT '+str(dst))
            state['skipped_files'] += 1; record(dict(path=str(rel), bytes=before.st_size, sha256=digest, reused=True)); return
        key = hashlib.sha256(str(rel).encode()).hexdigest()
        part = RUN/'partial'/key; meta = part.with_suffix('.json'); part.parent.mkdir(exist_ok=True)
        if meta.exists():
            previous = json.loads(meta.read_text())
            if previous != dict(source=str(src), identity=identity): raise RuntimeError('SOURCE_CHANGED '+str(src))
        else: atomic(meta, dict(source=str(src), identity=identity))
        h = hashlib.sha256(); offset = 0
        with src.open('rb') as reader:
            if part.exists():
                state['status'] = 'VERIFY_PARTIAL'
                with part.open('rb') as previous:
                    while block := previous.read(BLOCK):
                        original = reader.read(len(block))
                        if original != block: raise RuntimeError('PARTIAL_CONFLICT '+str(part))
                        h.update(block); offset += len(block)
            state['status'] = 'COPYING'; state['current_offset'] = offset
            with part.open('ab') as writer:
                while block := reader.read(BLOCK):
                    if shutil.disk_usage(TARGET.parent).free < 150*1024**3:
                        raise RuntimeError('Shared /data reserve below 150GiB')
                    writer.write(block); h.update(block); offset += len(block)
                    state['copied_bytes'] += len(block); state['current_offset'] = offset
                writer.flush(); os.fsync(writer.fileno())
        after = src.stat()
        if [after.st_size, after.st_mtime_ns] != identity or offset != before.st_size:
            raise RuntimeError('SOURCE_CHANGED '+str(src))
        shutil.copystat(src, part)
        os.link(part, dst)  # atomic create; fails rather than replacing an existing target
        part.unlink(); meta.unlink()
        state['copied_files'] += 1
        record(dict(path=str(rel), bytes=offset, sha256=h.hexdigest(), source_mtime_ns=before.st_mtime_ns))
    try:
        TARGET.mkdir(parents=True, exist_ok=True)
        for rel in ITEMS:
            path = SOURCE/rel
            state['source_inventory'][rel] = dict(inventory(path), du_bytes=du_bytes(path))
        atomic(RUN/'SOURCE_INVENTORY.json', dict(utc=now(), host=socket.gethostname(), source=str(SOURCE), items=state['source_inventory']))
        for rel in ITEMS:
            src = SOURCE/rel; dst = TARGET/rel
            if src.is_file(): copy_file(src,dst)
            else:
                for root, dirs, files in os.walk(src, followlinks=False):
                    parent = Path(root); out = TARGET/parent.relative_to(SOURCE); out.mkdir(parents=True,exist_ok=True)
                    for name in list(dirs):
                        p = parent/name
                        if p.is_symlink(): copy_file(p,out/name); dirs.remove(name)
                    for name in files: copy_file(parent/name,out/name)
                for root, dirs, files in os.walk(src, topdown=False):
                    parent = Path(root); shutil.copystat(parent, TARGET/parent.relative_to(SOURCE))
            state['status']='VERIFY_COUNTS'
            actual=inventory(dst); expected={k:v for k,v in state['source_inventory'][rel].items() if k!='du_bytes'}
            if actual != expected: raise RuntimeError('INVENTORY_MISMATCH '+rel+' '+str(actual)+' '+str(expected))
            state['completed'].append(rel)
            atomic(RUN/'completed'/((rel.replace('/','__'))+'.json'),dict(status='PASS', source=str(src), destination=str(dst), expected=state['source_inventory'][rel], actual=dict(actual,du_bytes=du_bytes(dst)), utc=now()))
        state['status']='VERIFY_CF_SHA'
        checked={}
        for name,expected in CF_SHA.items():
            actual=sha(TARGET/ITEMS[0]/name)
            if actual!=expected: raise RuntimeError('CF_SHA_MISMATCH '+name)
            checked[name]=actual
        state.update(status='COMPLETE', completed_utc=now(), current_file=None, cf_sha256=checked)
        atomic(RUN/'VERIFIED.json',dict(state,verified=True))
    except BaseException:
        state.update(status='FAILED', error=traceback.format_exc(), ended_utc=now())
        atomic(RUN/'FAILURE.json',state)
        raise
    finally:
        stopped.set(); thread.join(12); journal.close()
        atomic(RUN/'STATE.json',dict(state,heartbeat_utc=now()))


if __name__=='__main__': run()
