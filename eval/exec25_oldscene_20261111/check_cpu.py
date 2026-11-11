"""Minimal contract checks for only the authorized execute length change."""
import ast,hashlib,json
from pathlib import Path
H=Path(__file__).resolve().parent;E=H.parents[1];W=E/'validation/exec25_oldscene_20261111'
def read(p):return json.loads(p.read_text())
def main():
 for p in H.glob('*.py'):ast.parse(p.read_text(),filename=str(p))
 m=read(W/'MANIFEST.json');assert len(m['jobs'])==24
 tasks={j['task'] for j in m['jobs']};assert len(tasks)==8
 for task in tasks:
  jobs=[j for j in m['jobs'] if j['task']==task];assert {j['model'] for j in jobs}=={'B0','expanded_plain','expanded_bn'} and len({j['assigned_host'] for j in jobs})==1
  ds=[read(Path(j['descriptor'])) for j in jobs]
  assert len({json.dumps(d['scene_panel'],sort_keys=True) for d in ds})==1
  for d in ds:
   assert (d['execute_steps'],d['horizon'],d['denoise_steps'])==(25,50,10)
   assert len(d['scene_panel']['scenes'])==20
   c=read(Path(d['historical_contract']));assert c['panels'][task]==d['scene_panel'] and c['noise_contract']==d['noise_contract']
   if d['model']!='B0':
    old=read(E/'validation/scaleup50_reuse_20261110/descriptors'/('hist50_'+d['model']+'__'+task+'.json'))
    for key in ('checkpoint','interface','scene_panel','noise_contract','denoise_steps','horizon','historical_contract_sha256'):assert d[key]==old[key],(task,key)
   else:assert d['checkpoint']==c['official_model_checkpoint']
 tree=ast.parse((H/'worker.py').read_text());loops=[n for n in ast.walk(tree) if isinstance(n,ast.For) and isinstance(n.target,ast.Name) and n.target.id=='action']
 assert len(loops)==1 and ast.unparse(loops[0].iter)=='actions[:25]'
 assert "official_config.prepare_imports()" in (H/'serve.py').read_text()
 assert 'while not official.is_episode_end(env)' in (H/'worker.py').read_text()
 d=dict(passed=True,jobs=24,episodes=480,only_rollout_change='actions[:25]',all_three_models_same_node_per_task=True,source_sha256={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in H.glob('*.py')})
 (W/'CPU_CHECK.json').write_text(json.dumps(d,indent=2)+'\n');print(json.dumps({k:v for k,v in d.items() if k!='source_sha256'}))
if __name__=='__main__':main()
