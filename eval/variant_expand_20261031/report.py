import hashlib,json,sys
from pathlib import Path
E=Path(__file__).resolve().parents[2];sys.path.insert(0,str(E/'eval'))
import results_ledger_20261030 as ledger

def publish(base,spec):
 rows={}
 for model in ('expert',*spec['models']):
  files=sorted((base/model).glob('*/episode*/*/result.json'))
  if not files:continue
  data=[json.loads(p.read_text()) for p in files]
  def count(d):return dict(n=len(d),complete=sum(r.get('complete',False) for r in d),goal=sum(r.get('verdict',{}).get('original_goal_success') is True for r in d),hand=sum(r.get('verdict',{}).get('requested_arm_key_actions') is True for r in d),joint=sum(r.get('verdict',{}).get('constrained_success') is True for r in d),unknown=sum(r.get('complete',False) and r.get('verdict',{}).get('constrained_success') is None for r in d))
  rows[model]={v:count([r for r in data if r['variant']==v]) for v in ['standard','swap']}
  sm=base/model/'summary.json'
  if sm.exists():
   val=json.loads(sm.read_text());status=val.get('status','PARTIAL');summary=dict(machine=spec['machine'],batch_id=spec['batch_id'],model=model,counts=rows[model],summary=val,source_sha256={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in files+[sm]})
   h=hashlib.sha256(json.dumps(summary,sort_keys=True).encode()).hexdigest();out=base/'reports'/f'{model}.{h}.json';out.parent.mkdir(exist_ok=True)
   if not out.exists():
    with out.open('x') as f:json.dump(summary,f,indent=2)
    ledger.append([dict(evaluation_id='variant_expand_20261031/'+model,name=model+' / designated-arm whole task',status=status,eval_machine=spec['machine'],eval_batch=spec['batch_id'],eval_set_n=f'{len(data)}/120; standard and swap each60',whole=str(rows[model]),verdict='G/H/joint separately; expert failures retained, not a physical upper bound',sources=[str(out)])])
 return rows
