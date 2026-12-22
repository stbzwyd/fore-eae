"""New-noise execute50 outputs. No reuse of repeat0 outcomes."""
import json,hashlib,os
from pathlib import Path
H=Path(__file__).resolve().parent;E=H.parents[1];W=E/'validation/hist50_decline_repeat_20261113'
BASE=E.parent/'20261019_pi05_control_confirmation/evaluation/checkpoint030000_all50_100'
def read(p):
 try:return json.loads(Path(p).read_text())
 except FileNotFoundError:return {}
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def atomic(p,d):
 p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);q=p.with_name(p.name+f'.{os.getpid()}.tmp');q.write_text(json.dumps(d,indent=2)+'\n');q.replace(p)
def resolve(d,scene):
 p=Path(d['out'])/'episodes'/d['task']/f"episode{scene['episode']:03d}"/'result.json';r=read(p)
 if not r.get('complete'):return None
 assert r['task']==d['task'] and r['episode']==scene['episode'] and r['seed']==scene['seed'] and r['language']==scene['language']
 assert r['checkpoint']==d['checkpoint'] and r['model']==d['model'] and r['interface']==d['interface']
 assert (r['horizon'],r['execute_steps'],r['denoise_steps'],r['replicate'])==(50,50,10,1)
 assert r['noise_contract']==d['noise_contract'] and r['registration_sha256']==d['immutable_descriptor_sha256']
 return dict(episode=r['episode'],seed=r['seed'],success=bool(r['success']),steps=r['steps'],path=str(p),result_sha256=sha(p),norm_stats_sha256=r['norm_stats_sha256'],actual_host=r['actual_host'])
def summarize(d):
 p=Path(d['out'])/'summary.json';old=read(p)
 if old.get('complete') and old.get('descriptor_sha256')==d['immutable_descriptor_sha256']:return old
 c=read(d['historical_contract']);rows=[]
 for ep in d['episodes']:
  r=resolve(d,c['panels'][d['task']]['scenes'][ep])
  if r is not None:rows.append(r)
 s=dict(complete=len(rows)==100,valid_complete=len(rows)==100,episodes=len(rows),expected=100,successes=sum(r['success'] for r in rows),rows=rows,model=d['model'],task=d['task'],replicate=1,execute_steps=50,descriptor_sha256=d['immutable_descriptor_sha256'])
 atomic(p,s);return s
