"""Lightweight checks for exact registered comparisons, independent of GPUs."""
import ast,json,hashlib
from pathlib import Path
H=Path(__file__).resolve().parent;E=H.parents[1];W=E/'validation/sibling_swap_probe_20261116';p=json.loads((W/'PANEL.json').read_text())
assert len(p['pairs'])==5 and len(p['tasks'])==8 and len(p['models'])==5
assert sum(len(p['scenes'][t]) for t in p['tasks'])==240
assert (p['action_steps'],p['real_dims'],p['fractions'])==(25,14,[0,.25,.5])
assert hashlib.sha256(Path(p['historical_contract']).read_bytes()).hexdigest()==p['historical_contract_sha256']
for path in H.glob('*.py'):ast.parse(path.read_text())
for d in p['models'].values():assert (Path(d['checkpoint'])/'params/_METADATA').exists()
# Three observations of a scene travel together in the bootstrap.
from report import stats
rows=[dict(task='x',episode=i,ratio=float(i+1)) for i in range(3) for _ in range(3)]
s=stats(rows);assert s['n']==9 and s['scenes']==3 and s['median']==2
result=dict(status='PASS',checks=['scene_SHA','five_models_exist','eight_tasks_240_scenes','25_steps_14_executed_dims','3_fractions','syntax','scene_cluster_bootstrap'])
(W/'CPU_CHECK.json').write_text(json.dumps(result,indent=2));print(result)
