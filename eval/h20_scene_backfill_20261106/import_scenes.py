"""Import completed H20-generated expert scenes, verifying bytes and rebinding paths.
Original remote metadata is retained; model evaluations stay on A100.
"""
from pathlib import Path
import datetime,fcntl,hashlib,io,json,os,shlex,subprocess,sys,tarfile,time
H=Path(__file__).resolve().parent;E=H.parents[1];W=E/'validation/h20_scene_backfill_20261106';REMOTE='/home/yandong.wang/.local/bin/fore-remote';SOURCE=Path('/data/yandong.wang/workspace/fore/h20_shared_20261104/validation/h20_scene_backfill_20261106')
def read(p):return json.loads(p.read_text()) if p.exists() else {}
def put(p,v):
 p.parent.mkdir(exist_ok=True,parents=True);t=p.with_name(p.name+'.tmp');t.write_text(json.dumps(v,indent=2)+'\n');t.replace(p)
def sha(b):return hashlib.sha256(b).hexdigest()
def import_task(j):
 dest=E/'validation'/('added8_e0_20261106' if j['cohort']=='added8' else 'variant6_20261106')/'scenes'/j['task'];name=j['name'];receipts=W/'imports';receipts.mkdir(exist_ok=True)
 if (receipts/(name+'.json')).exists():return
 source=j['root'];code="import sys,io,tarfile,hashlib,json;from pathlib import Path;R=Path("+repr(source)+");task="+repr(j['task'])+";paths=list((R/'expert').rglob('*.pkl'))+[R/'runtime'/task/'progress.json',R/'runtime'/task/'COMPLETE.json',R/'panels'/(task+'.json')];m={'root':str(R),'files':[{'path':str(p.relative_to(R)),'sha256':hashlib.sha256(p.read_bytes()).hexdigest(),'size':p.stat().st_size} for p in paths]}\nwith tarfile.open(fileobj=sys.stdout.buffer,mode='w|gz') as t:\n for p in paths:t.add(p,arcname=str(p.relative_to(R)),recursive=False)\n b=json.dumps(m).encode();i=tarfile.TarInfo('TRANSFER_MANIFEST.json');i.size=len(b);t.addfile(i,io.BytesIO(b))"
 archive=W/'archives'/(name+'.'+str(time.time_ns())+'.tar.gz');archive.parent.mkdir(exist_ok=True)
 with archive.open('wb') as out:r=subprocess.run([REMOTE,'h20-3','--purpose','weight_source','--command',shlex.join(['python3','-c',code])],stdout=out,stderr=subprocess.PIPE,timeout=300)
 if r.returncode:raise RuntimeError('Archive transport rejected: '+r.stderr[-800:].decode(errors='replace'))
 with tarfile.open(archive,mode='r:gz') as t:
  m=json.load(t.extractfile('TRANSFER_MANIFEST.json'));data={f['path']:t.extractfile(f['path']).read() for f in m['files']}
 for f in m['files']:
  assert '..' not in Path(f['path']).parts and not Path(f['path']).is_absolute()
  assert len(data[f['path']])==f['size'] and sha(data[f['path']])==f['sha256']
 dest.mkdir(exist_ok=True,parents=True);put(dest/'IMPORTING.json',dict(source=source))
 for relative,b in data.items():
  target=dest/relative
  if relative.startswith('expert/'):
   if target.exists():assert sha(target.read_bytes())==sha(b),'Existing expert cache differs'
   else:target.parent.mkdir(exist_ok=True,parents=True);target.write_bytes(b)
  else:
   original=dest/'REMOTE_ORIGINALS'/relative;original.parent.mkdir(exist_ok=True,parents=True);original.write_bytes(b)
 for kind in ['progress.json','COMPLETE.json']:
  row=json.loads(data['runtime/'+j['task']+'/'+kind]);assert len(row['accepted'])==20
  for a in row['accepted']:
   a['expert_cache']=str(dest/'expert'/j['task']/f"episode{a['episode']:03d}"/'expert.pkl');assert sha(Path(a['expert_cache']).read_bytes())==a['expert_sha256']
  if kind=='COMPLETE.json':assert row['complete']
  put(dest/'runtime'/j['task']/kind,row)
 target=dest/'panels'/(j['task']+'.json');target.parent.mkdir(exist_ok=True,parents=True);target.write_bytes(data['panels/'+j['task']+'.json'])
 cmd=['/data/yandong.wang/workspace/fore/benchmarks/envs/robotwin-sim/bin/python','-B',str(E/'validation/scaleup_20261104/generate_eval_scenes.py'),'freeze','--root',str(dest),'--tasks',j['task']];r=subprocess.run(cmd,capture_output=True,text=True)
 if r.returncode:raise RuntimeError('Local scene binding failed: '+r.stderr[-1000:]+r.stdout[-500:])
 proof=dict(status='IMPORTED_EXACT_EXPERT_BYTES',task=j['task'],cohort=j['cohort'],source=source,destination=str(dest),archive=str(archive),sha256_per_file=m['files'],rebound_fields=['accepted[*].expert_cache path only'],original_metadata='REMOTE_ORIGINALS retained',model_based_selection=False,utc=datetime.datetime.now(datetime.timezone.utc).isoformat())
 put(receipts/(name+'.json'),proof);put(dest/'SOURCE_TRANSFER.json',proof);(dest/'IMPORTING.json').unlink()
 root=dest.parents[1];put(root/'jobs'/('scene_'+j['task'])/'TERMINAL.json',dict(status='COMPLETE',host='h20_pool',task=j['task'],utc=proof['utc'],import_receipt=str(receipts/(name+'.json'))))

def run():
 with (W/'import.lock').open('a') as lock:
  fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
  for _ in range(7*24*120):
   code="import json;from pathlib import Path;W=Path("+repr(str(SOURCE))+");m=json.loads((W/'MANIFEST.json').read_text());r={}\nfor j in m['jobs']:\n p=W/'jobs'/j['name']/'TERMINAL.json'\n if p.exists():r[j['name']]=json.loads(p.read_text())\nprint(json.dumps(r))"
   try:
    p=subprocess.run([REMOTE,'h20-3','--purpose','status','--command',shlex.join(['python3','-c',code])],capture_output=True,text=True,timeout=40);p.check_returncode();term=json.loads(p.stdout)
    for j in read(W/'MANIFEST.json')['jobs']:
     if term.get(j['name'],{}).get('status')=='COMPLETE':
      try:import_task(j)
      except Exception as ex:put(W/'errors'/(j['name']+'_'+str(time.time_ns())+'.json'),dict(error=repr(ex),utc=datetime.datetime.now(datetime.timezone.utc).isoformat()))
    count=len(list((W/'imports').glob('*.json'))) if (W/'imports').exists() else 0
    put(W/'IMPORT_STATUS.json',dict(utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),imported=count,expected=14,remote_jobs=term))
    if count==14:return
   except Exception as ex:put(W/'IMPORT_LAST_ERROR.json',dict(error=repr(ex),utc=datetime.datetime.now(datetime.timezone.utc).isoformat()))
   time.sleep(30)
if __name__=='__main__':run()
