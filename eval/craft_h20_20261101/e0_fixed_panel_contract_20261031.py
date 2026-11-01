"""CPU-only strict binding to an immutable evaluation expert-cache panel."""
import hashlib,json,os,shutil
from pathlib import Path

def digest(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def load_panel(binding,tasks,episodes):
 root=Path(binding['root']).resolve();manifest=Path(binding['manifest']).resolve()
 if manifest.parent!=root or digest(manifest)!=binding['manifest_sha256']:raise ValueError('Fixed expert panel manifest identity differs')
 data=json.loads(manifest.read_text());entries={(r['task'],r['episode']):r for r in data['entries']}
 selected=[]
 for task in tasks:
  for episode in episodes:
   row=entries.get((task,episode))
   if row is None:raise ValueError(f'Missing fixed expert entry: {task}/{episode}')
   source=root/row['target_relative_path']
   if not source.is_file() or digest(source)!=row['target_sha256']:raise ValueError(f'Missing or corrupt fixed expert cache: {source}')
   selected.append(row)
 return root,selected

def copy_strict(binding,destination,tasks,episodes):
 root,rows=load_panel(binding,tasks,episodes);destination=Path(destination).resolve()
 if root==destination:raise ValueError('Fixed panel cannot be evaluation output')
 entries=[]
 for row in rows:
  relative=Path(row['target_relative_path']);source=root/relative;target=destination/relative
  if not target.exists():
   if any((target.parent/n).exists() for n in ('result.json','rows.json')):raise ValueError('Never attach cache to existing rollout: '+str(target))
   target.parent.mkdir(parents=True,exist_ok=True);tmp=target.with_name(target.name+f'.{os.getpid()}.partial')
   shutil.copyfile(source,tmp)
   if digest(tmp)!=row['target_sha256']:raise ValueError('Expert copy readback mismatch')
   tmp.chmod(0o444);os.replace(tmp,target)
  if digest(target)!=row['target_sha256']:raise ValueError('Existing result cache differs from fixed panel')
  entries.append(dict(path=str(relative),status='paired',sha256=row['target_sha256']))
 receipt=dict(source=str(root),entries=entries,paired=len(entries),total=len(entries),strict_no_regeneration=True,panel_manifest=str(binding['manifest']),panel_manifest_sha256=binding['manifest_sha256'])
 p=destination/'expert_pairing.json';q=p.with_name(p.name+f'.{os.getpid()}.partial');q.write_text(json.dumps(receipt,indent=2)+'\n');os.replace(q,p)
 return receipt

def validate_copied(binding,out,tasks,episodes):
 _,rows=load_panel(binding,tasks,episodes);out=Path(out)
 for row in rows:
  p=out/row['target_relative_path']
  if not p.is_file() or digest(p)!=row['target_sha256']:raise ValueError('Required fixed cache missing/corrupt before worker: '+str(p))
 return rows
