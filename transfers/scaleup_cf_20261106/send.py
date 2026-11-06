"""Finite, resumable compressed transfer to true H20 shared /data. No fresh login."""
from pathlib import Path
import datetime,fcntl,hashlib,json,shlex,subprocess,time,zlib
H=Path(__file__).resolve().parent;E=H.parents[1];SOURCE=E/'training/cf_demos/scale16_s2000000_20261104_plus_existing_push_v1';CHUNK=64*1024**2
REMOTE='/home/yandong.wang/.local/bin/fore-remote';RECEIVER=str(E/'transfers/scaleup_cf_20261106/receive.py')
def put(p,d):
 t=p.with_name(p.name+'.tmp');t.write_text(json.dumps(d,indent=2)+'\n');t.replace(p)
def run():
 with (H/'send.lock').open('a') as guard:
  fcntl.flock(guard,fcntl.LOCK_EX|fcntl.LOCK_NB);started=time.time();total=sum((SOURCE/n).stat().st_size for n in ['images.npy','state.npy','segments.json','summary.json','DATA_READY.json']);verified=0
  for name in ['images.npy','state.npy','segments.json','summary.json','DATA_READY.json']:
   path=SOURCE/name;size=path.stat().st_size
   with path.open('rb') as src:
    offset=0
    while raw:=src.read(CHUNK):
     digest=hashlib.sha256(raw).hexdigest();receipt=H/'receipts'/name/str(offset);receipt.parent.mkdir(parents=True,exist_ok=True)
     if receipt.exists():verified+=len(raw);offset+=len(raw);continue
     data=zlib.compress(raw,1);argv=['python3',RECEIVER,'--file',name,'--offset',str(offset),'--total',str(size),'--size',str(len(raw)),'--sha',digest];success=False
     for retry in range(4):
      put(H/'CURRENT.json',dict(status='SENDING',utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),file=name,offset=offset,verified_bytes=verified,total_bytes=total,compressed_bytes=len(data),retry=retry,elapsed_seconds=time.time()-started))
      try:
       p=subprocess.run([REMOTE,'h20-3','--purpose','weight_destination','--command',shlex.join(argv)],input=data,capture_output=True,timeout=300)
       r=json.loads(p.stdout)
       if p.returncode==0 and r.get('ok') and r.get('sha256')==digest:
        put(receipt,r);success=True;break
       error=f'Exit {p.returncode}: '+p.stderr[-1000:].decode(errors='replace')
      except Exception as ex:error=repr(ex)
      put(H/'LAST_ERROR.json',dict(file=name,offset=offset,retry=retry,error=error,utc=datetime.datetime.now(datetime.timezone.utc).isoformat()));time.sleep(15)
     if not success:raise RuntimeError('Bounded transfer retries exhausted; verified chunks retained')
     verified+=len(raw);offset+=len(raw)
  put(H/'READY.json',dict(status='ALL_FILES_VERIFIED',utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),verified_bytes=verified,seconds=time.time()-started))
if __name__=='__main__':
 try:run()
 except Exception as ex:put(H/'FAILED.json',dict(error=repr(ex),utc=datetime.datetime.now(datetime.timezone.utc).isoformat()));raise
