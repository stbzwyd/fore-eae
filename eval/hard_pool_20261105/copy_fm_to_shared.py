"""Copy the one legacy local FM checkpoint once; verify physical shared files."""
import datetime
import fcntl
import hashlib
import json
import os
from pathlib import Path
import shutil
import socket
import time

SHARED = Path('/data/yandong.wang/workspace/fore/h20_shared_20261104')
SOURCE = Path('/home/yandong.wang/a100root/data/yandong.wang/workspace/fore/v2/runs/20261020_eae/checkpoints/pi05_aloha_full_base/motiona100_20261027_v2_push_s42/5000')
DEST = SHARED/'checkpoints/pi05_aloha_full_base/motiona100_20261027_v2_push_s42/5000'
WORK = SHARED/'validation/hard8_20261104_h20/elastic_20261105/fm_copy'


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name+'.tmp'); temp.write_text(json.dumps(value, indent=2)+'\n'); temp.replace(path)


def digest(path):
    value = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(8*1024*1024), b''): value.update(block)
    return value.hexdigest()


def main():
    if not socket.gethostname().startswith('dsw-256313-'): raise RuntimeError('Existing local source is on H20-4')
    os.umask(0); WORK.mkdir(parents=True, exist_ok=True)
    with (WORK/'copy.lock').open('a') as guard:
        fcntl.flock(guard, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if (WORK/'COMPLETE.json').exists(): return
        files = [Path(directory)/name for directory, _, names in os.walk(SOURCE, followlinks=True) for name in names]
        total = sum(p.stat().st_size for p in files)
        if shutil.disk_usage(SHARED).free < 150*1024**3+total: raise RuntimeError('Shared free-space reserve below 150GiB plus this checkpoint')
        for attempt in range(3):
            try:
                for source in files:
                    relative = source.relative_to(SOURCE); target = DEST/relative
                    receipt = WORK/'files'/str(relative).replace('/', '_')
                    previous = json.loads(receipt.read_text()) if receipt.exists() else {}
                    if target.exists() and previous.get('sha256') and digest(target) == previous['sha256']: continue
                    target.parent.mkdir(parents=True, exist_ok=True)
                    temp = target.with_name(target.name+'.copy_partial'); value = hashlib.sha256()
                    with source.open('rb') as reader, temp.open('wb') as writer:
                        while block := reader.read(8*1024*1024):
                            value.update(block); writer.write(block)
                    expected = value.hexdigest()
                    if digest(temp) != expected: raise IOError('Checkpoint readback SHA mismatch: '+str(relative))
                    temp.chmod(0o644); temp.replace(target)
                    write(receipt, dict(path=str(relative), size=target.stat().st_size, sha256=expected))
                    write(WORK/'CURRENT.json', dict(status='COPYING', current=str(relative), total_bytes=total,
                        copied_bytes=sum(p.stat().st_size for p in DEST.rglob('*') if p.is_file()), attempt=attempt,
                        utc=datetime.datetime.now(datetime.timezone.utc).isoformat()))
                assert (DEST/'params/_METADATA').is_file() and (DEST/'assets').is_dir()
                write(WORK/'COMPLETE.json', dict(status='PASS', source=str(SOURCE), checkpoint=str(DEST),
                    files=len(files), total_bytes=total, all_files_SHA_verified=True, physical_copy=True,
                    utc=datetime.datetime.now(datetime.timezone.utc).isoformat()))
                return
            except Exception as error:
                write(WORK/('ERROR_'+str(attempt)+'.json'), dict(error=repr(error), attempt=attempt))
                if attempt == 2: raise
                time.sleep(5)


if __name__ == '__main__': main()
