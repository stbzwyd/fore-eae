"""One-shot deployment recovery; preserve failed attempts and reuse approved recipe."""
from pathlib import Path
import datetime,fcntl,hashlib,json,os,subprocess,tarfile,time
E=Path(__file__).resolve().parents[2];H=Path(__file__).resolve().parent
S=Path('/data/yandong.wang/workspace/fore/h20_shared_20261104');W=S/'validation/plain_unblock_20261108'
def write(p,d):p.write_text(json.dumps(d,indent=2)+'\n')
def main():
 W.mkdir(exist_ok=True,parents=True)
 runtime=H/'runtime/arms/fm'
 # Prove both control locks are free; never unlink a lock inode.
 guards=[]
 for name in ['supervisor.lock','queue.lock']:
  f=(runtime/name).open('a+');fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB);guards.append(f)
 # Refuse recovery if an owned durable worker still exists.
 for receipt in (runtime/'jobs').glob('*/STARTED.json'):
  d=json.loads(receipt.read_text());pid=d.get('owner',{}).get('pid');proc=Path('/proc')/str(pid)
  if proc.exists() and proc.stat().st_uid==os.getuid():
   stat=(proc/'stat').read_text().rsplit(')',1)[1].split()
   if stat[0]!='Z' and int(stat[19])==d['owner'].get('start_ticks'):raise RuntimeError('Trainer still alive: '+str(pid))
 # Restore the exact original provenance receipts; no synthetic labels or seeds.
 pack=E/'transfers/plain_unblock_20261108/provenance.tar.gz'
 copied=[]
 with tarfile.open(pack,'r:gz') as tar:
  for member in tar.getmembers():
   rel=Path(member.name)
   if not member.isfile() or rel.is_absolute() or '..' in rel.parts or not member.name.startswith('eval/results/'):raise ValueError(member.name)
   data=tar.extractfile(member).read();p=E/rel;p.parent.mkdir(parents=True,exist_ok=True)
   if p.exists():assert p.read_bytes()==data,str(p)
   else:p.write_bytes(data)
   r=json.loads(data);assert r['seed']>=200000
   copied.append(dict(path=str(rel),sha256=hashlib.sha256(data).hexdigest()))
 stamp=datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%dT%H%M%SZ')
 archive=W/('failed_before_'+stamp);archive.mkdir()
 for p in [runtime/'jobs/fm_smoke50']+[runtime/n for n in ['CURRENT.json','CONTROLLER.json','SUPERVISOR.json']]:
  if p.exists():p.rename(archive/p.name)
 write(runtime/'CURRENT.json',dict(phase='QUEUED_PROVENANCE_DEPLOYMENT_FIXED',utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),archive=str(archive)))
 write(W/'DEPLOYMENT_RECOVERY.json',dict(utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),provenance_files=len(copied),files=copied,archive=str(archive),queue_locks_were_free=True,lock_files_not_deleted=True,recipe_unchanged=True))
 for f in guards:f.close()
 with (W/'finite_queue.log').open('a') as log:p=subprocess.Popen(['python3','-B','-u',str(H/'finite_queue.py'),'--arm','fm','--supervise'],stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,start_new_session=True,cwd=E)
 write(W/'STARTED.json',dict(pid=p.pid,utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),arm='fm',host=__import__('socket').gethostname()))
 print(json.dumps(dict(pid=p.pid,provenance_files=len(copied),archive=str(archive))))
if __name__=='__main__':main()
