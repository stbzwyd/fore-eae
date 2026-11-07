"""Create an isolated actual-file checkpoint copy; original P4000 stays read-only."""
from pathlib import Path
import datetime,json,os,subprocess,fcntl
E=Path(__file__).resolve().parents[2];H=Path(__file__).resolve().parent
SRC=E/'checkpoints/pi05_aloha_full_base/sep2x2_20261105_plain_s42/4000'
DST=E/'checkpoints/pi05_aloha_full_base/pnext_20261107_plain_s42_to9000/4000'
def main():
 with (H/'runtime/prepare.lock').open('a') as lock:
  fcntl.flock(lock,fcntl.LOCK_EX)
  receipt=H/'runtime/SOURCE_READY.json'
  if receipt.exists() and DST.exists():return
  source={str(p.relative_to(SRC)):p.stat().st_size for p in SRC.rglob('*') if p.is_file()}
  assert all(x in source for x in ['_CHECKPOINT_METADATA','train_state/_METADATA','params/_METADATA'])
  stage=DST.with_name('4000.preparing');stage.mkdir(parents=True,exist_ok=True)
  subprocess.run(['cp','-a','--reflink=auto',str(SRC)+'/.',str(stage)],check=True)
  actual={str(p.relative_to(stage)):p.stat().st_size for p in stage.rglob('*') if p.is_file()}
  assert actual==source,(len(actual),len(source))
  assert not stage.is_symlink() and not any(p.is_symlink() for p in stage.rglob('*'))
  if DST.exists():raise RuntimeError('Unexpected destination without READY; preserve and inspect')
  stage.rename(DST)
  proof=dict(status='READY',source=str(SRC),destination=str(DST),files=len(source),bytes=sum(source.values()),copy='cp -a --reflink=auto; actual directory/files, no directory symlinks',raw_params_optimizer_ema_preserved=True,utc=datetime.datetime.now(datetime.timezone.utc).isoformat())
  receipt.write_text(json.dumps(proof,indent=2)+'\n');print(json.dumps(proof),flush=True)
if __name__=='__main__':main()
