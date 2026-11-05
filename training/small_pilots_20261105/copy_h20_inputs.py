"""One-time physical B0/ctrl copy from H20-4 home to the shared data disk."""
from pathlib import Path
import datetime
import hashlib
import json
import os
import shutil
import time

SHARED = Path('/data/yandong.wang/workspace/fore/h20_shared_20261104')
WORK = SHARED/'training/small_pilots_20261105/runtime_h20/input_copy'
OLD = Path('/home/yandong.wang/a100root/data/yandong.wang/workspace/fore/v2/runs')
ITEMS = {
    'b0': (OLD/'20261019_pi05_control_confirmation/checkpoints/pi05_aloha_full_base/robotwin2_clean50x50_seed42_50k/30000',
           SHARED/'checkpoints/pi05_aloha_full_base/robotwin2_clean50x50_seed42_50k/30000'),
    'ctrl42': (OLD/'20261020_eae/checkpoints/pi05_aloha_full_base/s3B_ctrl_5k_g8/5000',
               SHARED/'checkpoints/pi05_aloha_full_base/s3B_ctrl_5k_g8/5000'),
}


def atomic(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name+'.tmp')
    temporary.write_text(json.dumps(value, indent=2)+'\n'); temporary.replace(path)


def main():
    os.umask(0)
    WORK.mkdir(parents=True, exist_ok=True)
    (SHARED/'checkpoints/pi05_aloha_full_base').mkdir(parents=True, exist_ok=True)
    records = {}
    for name, (source, target) in ITEMS.items():
        if (WORK/(name+'_COMPLETE.json')).exists():
            records[name] = json.loads((WORK/(name+'_COMPLETE.json')).read_text()); continue
        files = [p for p in source.rglob('*') if p.is_file()]
        if any(p.is_symlink() for p in source.rglob('*')):
            raise ValueError('Input unexpectedly contains symlinks')
        need = sum(p.stat().st_size for p in files)
        if shutil.disk_usage(SHARED).free - need < 150 * 2**30:
            raise RuntimeError('Insufficient shared free space for physical inputs')
        manifest = []
        for index, src in enumerate(files):
            rel = src.relative_to(source); dst = target/rel
            dst.parent.mkdir(parents=True, exist_ok=True)
            if dst.is_symlink(): raise ValueError('Target symlink')
            h = hashlib.sha256()
            if not dst.exists():
                tmp = dst.with_name(dst.name+'.pilot_copy.partial')
                with src.open('rb') as inp, tmp.open('wb') as out:
                    while block := inp.read(8 * 2**20): h.update(block); out.write(block)
                    out.flush(); os.fsync(out.fileno())
                tmp.replace(dst)
            else:
                with src.open('rb') as inp:
                    while block := inp.read(8 * 2**20): h.update(block)
            checked = hashlib.sha256()
            with dst.open('rb') as inp:
                while block := inp.read(8 * 2**20): checked.update(block)
            if checked.digest() != h.digest(): raise ValueError('Copy checksum mismatch '+str(dst))
            manifest.append(dict(path=str(rel), bytes=dst.stat().st_size, sha256=h.hexdigest()))
            atomic(WORK/'CURRENT.json', dict(phase='COPYING_VERIFIED', item=name, files=index+1,
                expected=len(files), bytes=sum(v['bytes'] for v in manifest), target=str(target),
                utc=datetime.datetime.now(datetime.timezone.utc).isoformat(), pid=os.getpid()))
        records[name] = dict(status='COMPLETE', source=str(source), destination=str(target), files=manifest,
            bytes=need, utc=datetime.datetime.now(datetime.timezone.utc).isoformat(), physical_files=True)
        atomic(WORK/(name+'_COMPLETE.json'), records[name])
    atomic(WORK/'COMPLETE.json', dict(status='COMPLETE', inputs=records,
        utc=datetime.datetime.now(datetime.timezone.utc).isoformat()))


if __name__ == '__main__':
    main()
