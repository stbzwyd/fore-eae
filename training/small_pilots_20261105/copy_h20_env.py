"""One-time physical copy of the already working H20 JAX environment."""
from pathlib import Path
import hashlib, json, os, shutil, subprocess, time, datetime
SHARED=Path('/data/yandong.wang/workspace/fore/h20_shared_20261104')
WORK=SHARED/'training/small_pilots_20261105/runtime_h20/env_copy'
PREFIX=Path('/home/yandong.wang/a100root')
ENV=Path('/data/yandong.wang/workspace/shared/envs/openpi-fore-v2')
SOURCE=PREFIX/str(ENV).lstrip('/')
def save(name,value):
    value.update(utc=datetime.datetime.now(datetime.timezone.utc).isoformat());WORK.mkdir(parents=True,exist_ok=True)
    tmp=WORK/(name+'.tmp');tmp.write_text(json.dumps(value,indent=2)+'\n');tmp.replace(WORK/name)
def main():
    os.umask(0)
    if (WORK/'COMPLETE.json').exists():return
    if shutil.disk_usage(SHARED).free<160*1024**3:raise RuntimeError('150 GiB reserve')
    interpreter=Path(os.readlink(SOURCE/'bin/python'))
    actual=PREFIX/str(interpreter).lstrip('/')
    if not actual.exists():raise FileNotFoundError(actual)
    roots=[(actual.parent.parent,interpreter.parent.parent),(SOURCE,ENV)]
    files=0;total=0
    for src,dst in roots:
        for p in src.rglob('*'):
            q=dst/p.relative_to(src)
            if p.is_dir() and not p.is_symlink():q.mkdir(parents=True,exist_ok=True);continue
            q.parent.mkdir(parents=True,exist_ok=True)
            if p.is_symlink():
                if not q.exists() and not q.is_symlink():q.symlink_to(os.readlink(p))
                continue
            if not q.exists() or q.stat().st_size!=p.stat().st_size:shutil.copy2(p,q)
            files+=1;total+=p.stat().st_size
            if files%500==0:save('CURRENT.json',dict(status='COPYING',files=files,bytes=total,path=str(q)))
    result=subprocess.run([str(ENV/'bin/python'),'-B','-c','import sys,numpy,jax; print(sys.version);print(numpy.__version__);print(jax.__version__); print(jax.devices())'],
        env=dict(os.environ,JAX_PLATFORMS='cpu',CUDA_VISIBLE_DEVICES=''),capture_output=True,text=True)
    record=dict(status='PASS' if result.returncode==0 else 'FAILED',files=files,bytes=total,
        source=str(SOURCE),destination=str(ENV),python=str(interpreter),returncode=result.returncode,
        stdout=result.stdout,stderr=result.stderr,physical_copy=True)
    save('COMPLETE.json' if result.returncode==0 else 'FAILED.json',record)
    if result.returncode:raise RuntimeError(result.stderr)
if __name__=='__main__':main()
