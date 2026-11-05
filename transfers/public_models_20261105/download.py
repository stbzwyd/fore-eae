"""Download pinned public weights to physical shared /data; no GPU or credentials."""
import argparse
import datetime as dt
import fcntl
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import shutil
import socket
import tarfile
import time
import urllib.request

HERE = Path(__file__).resolve().parent


def utc():
    return dt.datetime.now(dt.timezone.utc).isoformat()


def atomic(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name+f'.{os.getpid()}.tmp')
    temp.write_text(json.dumps(data, ensure_ascii=False, indent=2)+'\n')
    temp.replace(path)


def digest(path, info):
    sha = hashlib.sha256() if 'sha256' in info else hashlib.sha1()
    if 'git_blob_sha1' in info:
        sha.update(f'blob {path.stat().st_size}\0'.encode())
    with path.open('rb') as f:
        for chunk in iter(lambda:f.read(8*1024**2), b''):
            sha.update(chunk)
    return sha.hexdigest()


def valid(path, info):
    return (path.is_file() and not path.is_symlink() and path.stat().st_size == info['size']
            and digest(path, info) == info.get('sha256', info.get('git_blob_sha1')))


def fetch(path, info, progress):
    if path.exists():
        if valid(path, info):return 'EXISTING_VERIFIED'
        raise RuntimeError('Existing final file differs; retained without overwrite: '+str(path))
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_name(path.name+'.partial')
    for attempt in range(3):
        offset = partial.stat().st_size if partial.exists() else 0
        if offset > info['size']:
            partial.rename(partial.with_name(partial.name+f'.oversize.{time.time_ns()}'))
            offset = 0
        if offset == info['size']:
            if valid(partial, info):partial.replace(path);return 'DOWNLOADED_VERIFIED'
            partial.rename(partial.with_name(partial.name+f'.badsha.{time.time_ns()}'))
            offset = 0
        headers = {'User-Agent':'FORE-public-checkpoints/1.0'}
        if offset:headers['Range']=f'bytes={offset}-'
        try:
            request = urllib.request.Request(info['url'], headers=headers)
            with urllib.request.urlopen(request, timeout=90) as response:
                if offset and (response.status != 206 or not response.headers.get('Content-Range','').startswith(f'bytes {offset}-')):
                    raise RuntimeError('Server did not honor resume range; existing partial retained')
                with partial.open('ab' if offset else 'wb') as stream:
                    last = 0
                    while True:
                        data = response.read(8*1024**2)
                        if not data:break
                        stream.write(data);offset += len(data)
                        if offset > info['size']:raise RuntimeError('Response exceeds pinned file size')
                        if time.monotonic()-last > 5:
                            stream.flush();progress(offset, 'DOWNLOADING');last=time.monotonic()
                    stream.flush();os.fsync(stream.fileno())
            progress(offset, 'VERIFYING_SHA')
            if not valid(partial, info):raise RuntimeError('Pinned size or hash mismatch')
            partial.replace(path)
            return 'DOWNLOADED_VERIFIED'
        except Exception as exc:
            progress(offset, 'RETRY', error=repr(exc), attempt=attempt+1)
            if attempt == 2:raise
            time.sleep(5)


def extract(root, archive):
    destination=root/'checkpoint'
    ready=root/'EXTRACTED.json'
    if ready.exists():return json.loads(ready.read_text())
    pending=root/'checkpoint.extracting'
    if pending.exists():
        pending.rename(root/f'checkpoint.interrupted.{time.time_ns()}')
    pending.mkdir()
    with tarfile.open(archive, 'r:gz') as tf:
        members=tf.getmembers()
        size=sum(m.size for m in members if m.isfile())
        if size > 80*1024**3 or shutil.disk_usage(root).free < size+150*1024**3:
            raise RuntimeError('Unexpected archive expansion or insufficient free shared disk')
        for member in members:
            p=PurePosixPath(member.name)
            if p.is_absolute() or '..' in p.parts or not (member.isfile() or member.isdir()):
                raise RuntimeError('Archive has unsafe/non-regular member; archive retained: '+member.name)
        tf.extractall(pending, members=members)
    if destination.exists():raise RuntimeError('Existing extraction destination retained')
    pending.replace(destination)
    inventory=[dict(path=str(p.relative_to(destination)), bytes=p.stat().st_size)
               for p in destination.rglob('*') if p.is_file()]
    value=dict(status='EXTRACTED', utc=utc(), path=str(destination), files=inventory,
               total_bytes=sum(v['bytes'] for v in inventory), directory_symlinks=False)
    atomic(ready,value)
    return value


def run(manifest_path):
    manifest=json.loads(manifest_path.read_text())
    destination=Path(manifest['destination'])
    destination.mkdir(parents=True,exist_ok=True)
    if destination.is_symlink():raise RuntimeError('Requested checkpoint root must be physical directory')
    state_path=HERE/'STATE.json'
    state=dict(status='RUNNING',utc=utc(),pid=os.getpid(),host=socket.gethostname(),
               destination=str(destination),models={},gpu_started=False)
    with (HERE/'download.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        for model in manifest['models']:
            root=destination/model['key'];root.mkdir(exist_ok=True)
            if root.is_symlink():raise RuntimeError('Model path must be physical')
            atomic(root/'SOURCE_MANIFEST.json',model)
            record=dict(status='RUNNING',source=model['source'],scope=model['scope'],
                        path=str(root),total_bytes=sum(f['size'] for f in model['files']),files={})
            state['models'][model['key']]=record
            try:
                required=sum(f['size'] for f in model['files'])
                if shutil.disk_usage(root).free < required+manifest['min_free_bytes']:
                    raise RuntimeError('Shared free disk would fall below150GiB')
                for info in model['files']:
                    file_path=root/info['path']
                    def progress(done, phase, **more):
                        record.update(status=phase,current_file=info['path'],current_bytes=done,
                                      current_total=info['size'],**more)
                        state.update(utc=utc());atomic(state_path,state)
                    result=fetch(file_path, info, progress)
                    record['files'][info['path']]=dict(status=result,bytes=info['size'])
                    state.update(utc=utc());atomic(state_path,state)
                if model.get('extract_archive'):
                    record.update(status='EXTRACTING');atomic(state_path,state)
                    record['extracted']=extract(root, root/model['files'][0]['path'])
                record.update(status='COMPLETE',finished_utc=utc(),verified=True)
                atomic(root/'DOWNLOAD_COMPLETE.json',dict(record,revision=model['revision']))
            except Exception as exc:
                record.update(status='FAILED',error=repr(exc),utc=utc())
            state.update(utc=utc());atomic(state_path,state)
        state['status']='COMPLETE' if all(r['status']=='COMPLETE' for r in state['models'].values()) else 'PARTIAL_FAILURE'
        state.update(utc=utc());atomic(state_path,state)
        text='# Public RoboTwin checkpoints\n\nPhysical shared files; each A100/H20 cluster downloads once.\n\n'
        for model in manifest['models']:
            text+=f"- **{model['name']}**: `{model['key']}/`; {model['scope']}. Source: {model['source']}\n"
        text+='\nPi0.5 already exists and was not downloaded again. Do not treat the Pi0 single-task model as a50-task baseline.\n'
        (destination/'README_PUBLIC_MODELS_20261105.md').write_text(text)
        print(json.dumps(state,ensure_ascii=False),flush=True)
        return 0 if state['status']=='COMPLETE' else 1


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--manifest',type=Path,default=HERE/'MANIFEST.json')
    args=parser.parse_args();raise SystemExit(run(args.manifest))
