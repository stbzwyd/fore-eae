"""Receive one compressed data chunk. Verify framing and SHA before writing."""
import argparse,json,sys,zlib,hashlib,os,shutil
from pathlib import Path
ROOT=Path('/data/yandong.wang/workspace/fore/v2/runs/20261020_eae/training/cf_demos/scale16_s2000000_20261104_plus_existing_push_v1')
def main():
 p=argparse.ArgumentParser();p.add_argument('--file',required=True,choices=['images.npy','state.npy','segments.json','summary.json','DATA_READY.json']);p.add_argument('--offset',type=int,required=True);p.add_argument('--total',type=int,required=True);p.add_argument('--size',type=int,required=True);p.add_argument('--sha',required=True);a=p.parse_args()
 ROOT.mkdir(exist_ok=True,parents=True)
 if shutil.disk_usage(ROOT).free<150*1024**3:raise RuntimeError('150GiB shared-space floor reached')
 done=ROOT/'.transfer_receipts'/a.file/str(a.offset);done.parent.mkdir(exist_ok=True,parents=True)
 if done.exists():
  r=json.loads(done.read_text())
  if r.get('sha256')==a.sha and r.get('size')==a.size:print(json.dumps(dict(ok=True,already=True,**r)));return
  raise ValueError('Existing verified chunk differs')
 packed=sys.stdin.buffer.read();raw=zlib.decompress(packed)
 assert len(raw)==a.size and hashlib.sha256(raw).hexdigest()==a.sha
 assert 0<=a.offset and a.offset+a.size<=a.total
 partial=ROOT/(a.file+'.transfer_partial');fd=os.open(partial,os.O_CREAT|os.O_RDWR,0o664)
 try:
  os.ftruncate(fd,a.total)
  n=os.pwrite(fd,raw,a.offset);assert n==a.size;os.fdatasync(fd)
 finally:os.close(fd)
 receipt=dict(sha256=a.sha,size=a.size,offset=a.offset,total=a.total)
 tmp=done.with_name(done.name+'.tmp');tmp.write_text(json.dumps(receipt)+'\n');tmp.replace(done)
 # A file is exposed only after every contiguous chunk has been verified.
 receipts=sorted((json.loads(p.read_text()) for p in done.parent.iterdir() if p.name.isdigit()),key=lambda r:r['offset']);end=0
 for r in receipts:
  assert r['offset']==end;end+=r['size']
 if end==a.total:
  final=ROOT/a.file
  if final.exists():raise FileExistsError('Existing destination retained: '+str(final))
  partial.replace(final)
 print(json.dumps(dict(ok=True,sha256=a.sha,size=a.size,file_complete=end==a.total)))
if __name__=='__main__':main()
