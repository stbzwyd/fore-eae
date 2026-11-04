"""Materialize approved runtime/data in the user's physical H20 workspace.

Existing destination files and all source files are retained. No directory
symlinks replace the workspace, project or data roots. Runtime package-internal
symlinks retain the existing environment layout.
"""
import argparse
import datetime
import fcntl
import json
import os
from pathlib import Path
import shutil
import socket
import stat
import subprocess
import time
import traceback

OLD = Path('/data/yandong_claude_xfer/fore_eae')
WORKSPACE = Path('/data/yandong.wang/workspace')
NEW = WORKSPACE/'fore/h20_shared_20261104'
SOURCE_LOCAL = Path('/home/yandong.wang/a100root/data/yandong.wang/workspace')
STATE = NEW/'validation/gpu_pool_20261104/physical_copy'


def now():
    return datetime.datetime.now(datetime.timezone.utc).isoformat()


def atomic(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp=path.with_name(path.name+f'.{os.getpid()}.tmp')
    temp.write_text(json.dumps(value,indent=2)+'\n');temp.replace(path)


class Copier:
    def __init__(self, label, materialize=False):
        self.label=label;self.materialize=materialize
        self.files=0;self.bytes=0;self.kept=0;self.links=0;self.last=0
    def progress(self, source):
        if time.time()-self.last>=15:
            atomic(STATE/f'{self.label}_CURRENT.json',dict(phase='COPY',source=str(source),
                files=self.files,bytes=self.bytes,existing_kept=self.kept,links=self.links,utc=now()))
            self.last=time.time()
    def copy(self,source,dest,seen=()):
        self.progress(source)
        if source.is_symlink():
            if self.materialize:
                resolved=source.resolve()
                if not resolved.exists() and str(resolved).startswith(str(WORKSPACE)+'/'):
                    resolved=SOURCE_LOCAL/resolved.relative_to(WORKSPACE)
                if str(resolved) in seen:raise RuntimeError('Source link cycle: '+str(source))
                return self.copy(resolved,dest,(*seen,str(resolved)))
            if os.path.lexists(dest):self.kept+=1;return
            dest.parent.mkdir(parents=True,exist_ok=True)
            dest.symlink_to(os.readlink(source));self.links+=1;return
        if source.is_dir():
            if dest.is_symlink():raise RuntimeError('Destination directory must be physical: '+str(dest))
            if not dest.exists():
                dest.mkdir(parents=True,exist_ok=True)
                dest.chmod(0o755 if self.label=='runtime' else 0o777)
            for child in source.iterdir():
                if child.name.endswith(('.partial','.tmp')) or '.partial.' in child.name:
                    continue
                self.copy(child,dest/child.name,seen)
            return
        if not source.is_file():raise FileNotFoundError(str(source))
        if os.path.lexists(dest):self.kept+=1;return
        dest.parent.mkdir(parents=True,exist_ok=True)
        temp=dest.with_name(dest.name+f'.copying_{os.getpid()}')
        shutil.copy2(source,temp)
        mode=stat.S_IMODE(source.stat().st_mode)
        temp.chmod((mode|0o044|(0o011 if mode&0o111 else 0)) if self.label=='runtime'
                   else (0o666 if source.name.endswith('.lock') else 0o644))
        # No running destination producer is overwritten. The roots are new;
        # explicit deployment files which appeared concurrently are retained.
        if dest.exists():temp.unlink();self.kept+=1;return
        temp.replace(dest);self.files+=1;self.bytes+=dest.stat().st_size


def size(path):
    result=subprocess.run(['du','-sb',str(path)],text=True,capture_output=True,timeout=120)
    return int(result.stdout.split()[0]) if result.returncode==0 else None


def jobs(mode):
    if mode=='runtime':
        return [(OLD/'runtime_workspace_20261104'/p,WORKSPACE/p) for p in ('fore','shared')]
    if mode=='metadata':
        return [(OLD/'validation'/name/'fresh_scenes',NEW/'validation'/name/'fresh_scenes') for name in
                ('scaleup_20261104_early_h20','hard8_20261104_h20')]
    return [(OLD/name,NEW/name) for name in ('training','checkpoints') if (OLD/name).exists()]


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--mode',choices=['runtime','metadata','data'],required=True)
    parser.add_argument('--execute',action='store_true');args=parser.parse_args()
    work=jobs(args.mode)
    if not args.execute:
        print(json.dumps(dict(mode=args.mode,jobs=[(str(a),str(b)) for a,b in work],source_retained=True)));return
    assert socket.gethostname()=='dsw-256313-7c5577578f-l44qk'
    assert not WORKSPACE.is_symlink() and not NEW.is_symlink()
    STATE.mkdir(parents=True,exist_ok=True)
    with (STATE/f'{args.mode}.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if (STATE/f'{args.mode}_READY.json').exists():return
        if args.mode=='runtime':
            assert (OLD/'validation/gpu_pool_20261104/runtime_export/READY.json').exists()
            # Required top-level package, distinct from nvidia/cusparselt.
            rel=Path('shared/envs/starvla-a100/lib/python3.10/site-packages/cusparselt')
            src=SOURCE_LOCAL/rel
            if not src.exists():raise FileNotFoundError('H20 source cusparselt missing: '+str(src))
            extra=Copier('runtime_support')
            extra.copy(src,OLD/'runtime_workspace_20261104'/rel)
        inventory=[dict(source=str(a),target=str(b),bytes=size(a)) for a,b in work]
        atomic(STATE/f'{args.mode}_PLAN.json',dict(jobs=inventory,total_bytes=sum(x['bytes'] or 0 for x in inventory),
               pid=os.getpid(),host=socket.gethostname(),utc=now(),source_retained=True))
        copier=Copier(args.mode,materialize=args.mode!='runtime')
        for source,target in work:copier.copy(source,target)
        receipt=dict(status='READY',mode=args.mode,files=copier.files,bytes=copier.bytes,
            existing_kept=copier.kept,package_links=copier.links,source_retained=True,
            physical_workspace=str(WORKSPACE),physical_data_root=str(NEW),utc=now(),
            note='File copy completed; no model behavior or training readiness asserted')
        atomic(STATE/f'{args.mode}_READY.json',receipt)
        atomic(STATE/f'{args.mode}_CURRENT.json',dict(phase='READY',**receipt))
        print(json.dumps(receipt),flush=True)


if __name__=='__main__':
    try:main()
    except BaseException:
        if STATE.exists():atomic(STATE/f'FAILURE_{os.getpid()}_{time.time_ns()}.json',dict(error=traceback.format_exc(),utc=now()))
        raise
