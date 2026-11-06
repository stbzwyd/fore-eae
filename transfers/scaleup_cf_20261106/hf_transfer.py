"""Lossless CF transfer through the already authorized private HF repository.
All dataset bytes, staging and download cache stay on physical /data.
"""
from pathlib import Path
import argparse,datetime,fcntl,hashlib,json,os,subprocess,time,zlib
H=Path(__file__).resolve().parent;E=H.parents[1];SOURCE=E/'training/cf_demos/scale16_s2000000_20261104_plus_existing_push_v1'
REPO='stbzwyd/fore-eae-ckpts';PREFIX='datasets/scale16_342866_20261106';CHUNK=512*1024**2
FILES=['images.npy','state.npy','segments.json','summary.json','DATA_READY.json']
def now():return datetime.datetime.now(datetime.timezone.utc).isoformat()
def put(p,r):
 p.parent.mkdir(exist_ok=True,parents=True);t=p.with_name(p.name+'.tmp');t.write_text(json.dumps(r,indent=2)+'\n');t.replace(p)
def upload():
 from huggingface_hub import HfApi,CommitOperationAdd
 api=HfApi();index=read(H/'HF_INDEX.json') or dict(status='UPLOADING',repository=REPO,prefix=PREFIX,total_bytes=sum((SOURCE/n).stat().st_size for n in FILES),files={n:dict(size=(SOURCE/n).stat().st_size,chunks=[]) for n in FILES})
 cache=H/'hf_upload_cache';cache.mkdir(exist_ok=True);started=time.time()
 for name in FILES:
  f=index['files'][name];present={c['offset'] for c in f['chunks']};ops=[];staged=[]
  with (SOURCE/name).open('rb') as src:
   offset=0
   while raw:=src.read(CHUNK):
    if offset in present:offset+=len(raw);continue
    digest=hashlib.sha256(raw).hexdigest();p=cache/(name+'.'+str(offset)+'.z');p.write_bytes(zlib.compress(raw,1));remote=PREFIX+'/chunks/'+name+'/'+str(offset)+'_'+digest+'.z';meta=dict(offset=offset,size=len(raw),sha256=digest,path=remote,compressed_size=p.stat().st_size);f['chunks'].append(meta);staged.append(p);ops.append(CommitOperationAdd(path_in_repo=remote,path_or_fileobj=str(p)));offset+=len(raw)
    if len(ops)>=2 or offset==f['size']:
     index['utc']=now();index['uploaded_raw_bytes']=sum(c['size'] for v in index['files'].values() for c in v['chunks']);data=json.dumps(index,indent=2).encode();operations=[*ops,CommitOperationAdd(path_in_repo=PREFIX+'/INDEX.json',path_or_fileobj=data)]
     for retry in range(4):
      put(H/'HF_UPLOAD_CURRENT.json',dict(status='UPLOADING',utc=now(),file=name,uploaded_raw_bytes=index['uploaded_raw_bytes'],total_bytes=index['total_bytes'],retry=retry,elapsed_seconds=time.time()-started))
      try:r=api.create_commit(repo_id=REPO,operations=operations,commit_message='Transfer expanded CF data: '+name+' through '+str(offset));break
      except Exception as ex:
       put(H/'HF_UPLOAD_ERROR.json',dict(error=repr(ex),utc=now(),file=name,offset=offset,retry=retry))
       if retry==3:raise
       time.sleep(15)
     index['commit']=r.oid;put(H/'HF_INDEX.json',index)
     for p in staged:p.unlink()
     ops=[];staged=[]
 index['status']='READY';index['utc']=now();r=api.upload_file(repo_id=REPO,path_in_repo=PREFIX+'/INDEX.json',path_or_fileobj=json.dumps(index,indent=2).encode(),commit_message='Complete verified expanded CF data transfer source');put(H/'HF_UPLOAD_READY.json',dict(index,commit=r.oid))
def read(p):return json.loads(p.read_text()) if p.exists() else {}
def download():
 import shutil
 from huggingface_hub import hf_hub_download
 shared=Path('/data/yandong.wang/workspace/fore/h20_shared_20261104');runtime=shared/'validation/scaleup_cf_transfer_20261106';runtime.mkdir(exist_ok=True,parents=True);cache=shared/'cache/scaleup_cf_transfer_20261106';SOURCE.mkdir(exist_ok=True,parents=True)
 with (runtime/'download.lock').open('a') as guard:
  fcntl.flock(guard,fcntl.LOCK_EX|fcntl.LOCK_NB)
  for _ in range(7*24*120):
   try:
    if shutil.disk_usage(SOURCE).free<150*1024**3:raise RuntimeError('150GiB shared-space floor reached')
    idx=Path(hf_hub_download(repo_id=REPO,filename=PREFIX+'/INDEX.json',cache_dir=str(cache),force_download=True));index=json.loads(idx.read_text());verified=0
    for name in FILES:
     f=index['files'][name];part=SOURCE/(name+'.hf_transfer_partial');receipts=runtime/'chunks'/name;receipts.mkdir(exist_ok=True,parents=True)
     for c in sorted(f['chunks'],key=lambda c:c['offset']):
      receipt=receipts/str(c['offset'])
      if receipt.exists():verified+=c['size'];continue
      if name=='DATA_READY.json' and any(not (SOURCE/n).exists() for n in FILES[:-1]):continue
      packed=Path(hf_hub_download(repo_id=REPO,filename=c['path'],cache_dir=str(cache)));raw=zlib.decompress(packed.read_bytes());assert len(raw)==c['size'] and hashlib.sha256(raw).hexdigest()==c['sha256']
      fd=os.open(part,os.O_CREAT|os.O_RDWR,0o664)
      try:os.ftruncate(fd,f['size']);assert os.pwrite(fd,raw,c['offset'])==len(raw);os.fdatasync(fd)
      finally:os.close(fd)
      put(receipt,c);verified+=c['size'];put(runtime/'CURRENT.json',dict(status='DOWNLOADING',utc=now(),file=name,verified_bytes=verified,total_bytes=index['total_bytes']))
     covered=sum(c['size'] for c in f['chunks'] if (receipts/str(c['offset'])).exists())
     if covered==f['size'] and not (SOURCE/name).exists():part.replace(SOURCE/name)
    if all((SOURCE/n).exists() for n in FILES):put(runtime/'READY.json',dict(status='ALL_FILES_VERIFIED',utc=now(),index=index,root=str(SOURCE)));return
    put(runtime/'CURRENT.json',dict(status='WAIT_NEXT_UPLOADED_CHUNKS',utc=now(),verified_bytes=verified,total_bytes=index['total_bytes']))
   except Exception as ex:put(runtime/'LAST_ERROR.json',dict(utc=now(),error=repr(ex)))
   time.sleep(30)
if __name__=='__main__':
 a=argparse.ArgumentParser();a.add_argument('mode',choices=['upload','download']);args=a.parse_args()
 if args.mode=='upload':
  with (H/'hf_upload.lock').open('a') as f:
   fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
   try:upload()
   except Exception as ex:put(H/'HF_UPLOAD_FAILED.json',dict(error=repr(ex),utc=now()));raise
 else:download()
