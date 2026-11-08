"""Complete interrupted physical shared-data deployment; no symlink substitutions."""
from pathlib import Path
import datetime,fcntl,json,os,subprocess,shutil
S=Path('/data/yandong.wang/workspace/fore/h20_shared_20261104');E=Path(__file__).resolve().parents[2];W=S/'validation/scaleup_recovery_20261108';W.mkdir(exist_ok=True,parents=True)
def put(name,value):
 p=W/name;t=p.with_suffix('.partial');t.write_text(json.dumps(value,indent=2)+'\n');t.replace(p)
def main():
 os.umask(0)
 with (W/'inputs.lock').open('a') as guard:
  fcntl.flock(guard,fcntl.LOCK_EX|fcntl.LOCK_NB)
  old=Path('/data/yandong_claude_xfer/fore_eae')
  items=[(old/'training/h20_public_base_20261026/lerobot',S/'training/h20_public_base_20261026/lerobot'),(old/'training/h20_public_base_20261026/hf_datasets_cache',S/'training/h20_public_base_20261026/hf_datasets_cache'),(old/'eval/step_annotations/clean50',E/'eval/step_annotations/clean50')]
  for i,(src,dst) in enumerate(items):
   receipt=W/f'COPY_{i}.json'
   if receipt.exists():continue
   if shutil.disk_usage(S).free<150*1024**3:raise RuntimeError('Shared disk below150GiB; preserve progress')
   dst.mkdir(parents=True,exist_ok=True);put('INPUTS_CURRENT.json',dict(phase='COPYING_CANONICAL_INPUTS',source=str(src),destination=str(dst),utc=datetime.datetime.now(datetime.timezone.utc).isoformat()))
   with (W/f'copy_{i}.log').open('a') as log:subprocess.run(['cp','-r','--preserve=timestamps','--no-preserve=ownership',str(src)+'/.',str(dst)],stdout=log,stderr=subprocess.STDOUT,check=True)
   subprocess.run(['chmod','-R','a+rwX',str(dst)],check=True)
   src_files={str(p.relative_to(src)):p.stat().st_size for p in src.rglob('*') if p.is_file()};assert all((dst/r).is_file() and (dst/r).stat().st_size==n for r,n in src_files.items())
   put(receipt.name,dict(source=str(src),destination=str(dst),files=len(src_files),bytes=sum(src_files.values()),physical_copy=True))
  dataset=S/'training/h20_public_base_20261026/lerobot';assert len(list(dataset.rglob('*.parquet')))==2500;assert list(dataset.rglob('meta/info.json'))
  put('INPUTS_READY.json',dict(status='READY',utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),parquet_files=2500,new_cache_on_canonical_data=True))
if __name__=='__main__':main()
