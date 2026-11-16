"""Fetch the exact official LeRobot release; no conversion of the old 130-task data."""
import datetime
import json
import os
from pathlib import Path
import threading
import time

from huggingface_hub import HfApi, snapshot_download

HERE = Path(__file__).resolve().parent
REPO = 'physical-intelligence/libero'


def write(name, value):
    p = HERE / name
    tmp = p.with_suffix('.pending.json')
    tmp.write_text(json.dumps(value, indent=2))
    os.replace(tmp, p)


def main():
    status = json.loads((HERE/'PLAN.json').read_text())
    status.update(status='FETCHING_OFFICIAL_LEROBOT_DATA', pid=os.getpid())
    stop = threading.Event()
    def heartbeat():
        while not stop.is_set():
            status['utc'] = datetime.datetime.now(datetime.timezone.utc).isoformat()
            write('STATUS.json', status)
            stop.wait(30)
    thread = threading.Thread(target=heartbeat, daemon=True)
    thread.start()
    try:
        info = HfApi().dataset_info(REPO, files_metadata=True)
        status['dataset_revision'] = info.sha
        manifest = [{'path': f.rfilename, 'size': f.size,
                     'lfs_sha256': getattr(f.lfs, 'sha256', None)} for f in info.siblings]
        write('DATA_SOURCE.json', dict(repo=REPO, revision=info.sha, files=manifest))
        status['expected_bytes'] = sum(f['size'] or 0 for f in manifest)
        snapshot_download(REPO, repo_type='dataset', revision=info.sha,
                          local_dir=HERE/'data'/REPO, max_workers=4)
        root = HERE/'data'/REPO
        missing = [f['path'] for f in manifest if not (root/f['path']).is_file()
                   or (f['size'] is not None and (root/f['path']).stat().st_size != f['size'])]
        if missing:
            raise RuntimeError('Missing/incomplete files: '+str(missing[:8]))
        write('DATA_READY.json', dict(repo=REPO, revision=info.sha,
                                     files=len(manifest), bytes=status['expected_bytes']))
        status['status'] = 'DATA_READY_MODEL_SMOKE_PENDING'
    except Exception as exc:
        status.update(status='DATA_PREPARATION_FAILED', error=type(exc).__name__+': '+str(exc)[:600])
        raise
    finally:
        stop.set(); thread.join()
        status['utc'] = datetime.datetime.now(datetime.timezone.utc).isoformat()
        write('STATUS.json', status)


if __name__ == '__main__':
    main()
