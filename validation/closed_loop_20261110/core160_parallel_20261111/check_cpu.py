import ast,hashlib,importlib.util,json,sys
from pathlib import Path
H=Path(__file__).resolve().parent;E=H.parents[2];sys.path.insert(0,str(E/'eval/coverage_20261109'))
import dispatch_policy_20261110 as policy
plan=json.loads((H/'PLAN.json').read_text());jobs=json.loads((H/'MANIFEST.json').read_text())['jobs'];base=json.loads(Path(plan['parent']['descriptor']).read_text());keys=('checkpoint','episodes','scene_panel','replicate','execute','task_config','interface','query_count','condition','arm')
for j in jobs:
 d=json.loads(Path(j['descriptor']).read_text())
 for k in keys:assert d.get(k)==base.get(k),(k,j['name'])
 assert d['tasks'][0]!=plan['current_task'] and plan['done_at_registration'][d['tasks'][0]]==0
 assert policy.experiment_freeze.allows(j),j['name']
 assert policy.rank(j)==-4,policy.rank(j)
assert len(set(t for j in jobs for t in json.loads(Path(j['descriptor']).read_text())['tasks']))==5
for f in ('controller.py','core_parallel_20261111.py'):ast.parse((E/'eval/closed_loop_20261110'/f).read_text())
# Native noise depends on scene/episode/call/replicate, never task-list/shard position.
s=ast.parse((E/'eval/eae_run.py').read_text());noise=next(n for n in s.body if isinstance(n,ast.FunctionDef) and n.name=='noise');assert [a.arg for a in noise.args.args]==['scene_seed','episode','call','replicate']
r=dict(status='PASS',checks=['Five unique unstarted tasks; original current task excluded','Frozen checkpoint/scenes/noise/execute/task config preserved; user allowlist + rank-4 route accepted','Original worker noise independent of task/shard scheduling'],jobs=len(jobs),no_gpu=True)
(H/'CPU_CHECK.json').write_text(json.dumps(r,indent=2)+'\n');print(json.dumps(r))
