import importlib.util,json,hashlib,sys,tempfile
from pathlib import Path
H=Path(__file__).resolve().parent;E=H.parents[1];sys.path.insert(0,str(H))
from e0_fixed_panel_contract_20261031 import load_panel,copy_strict,validate_copied
import controller_r4 as c
import step_eval_fixed_panel_20261031 as worker
D=E/'validation/status_20261031/queue_fixed_panel';D.mkdir(parents=True,exist_ok=True);checks=[]
plan=json.loads((H/'E0_REPAIR_COMPOSITE_PLAN.json').read_text());m=json.loads(Path(plan['registry']).read_text());binding=plan['expert_panel'];entries=json.loads(Path(binding['manifest']).read_text())['entries'];tasks=list(dict.fromkeys(r['task'] for r in entries));eps=list(range(20))
root,selected=load_panel(binding,tasks,eps);assert len(selected)==160;checks.append('all160_fixed_source_sha')
dest=Path(tempfile.mkdtemp(prefix='strict_copy_contract_',dir=D));target=dest/'beat_block_hammer/episode000/expert.pkl';receipt=copy_strict(binding,dest,['beat_block_hammer'],[0]);assert receipt['paired']==receipt['total']==1;validate_copied(binding,dest,['beat_block_hammer'],[0]);checks.append('strict_copy_without_source_spec_json')
saved=target.read_bytes();target.chmod(0o644);target.write_bytes(b'corrupt')
try:validate_copied(binding,dest,['beat_block_hammer'],[0]);raise AssertionError('accepted corrupt cache')
except ValueError:pass
target.write_bytes(saved);target.chmod(0o444);hold=target.with_name('expert.pkl.test_held');target.rename(hold)
try:validate_copied(binding,dest,['beat_block_hammer'],[0]);raise AssertionError('accepted missing cache')
except ValueError:pass
hold.rename(target);checks.append('missing_and_corrupt_destination_fail_closed')
try:range(worker.NoPlanningFallback());raise AssertionError('expert replanning allowed')
except RuntimeError as e:assert 'forbidden' in str(e)
checks.append('no_regeneration_even_if_cache_disappears_after_precheck')
for item in plan['composites']:
 keys=[(r['task'],r['episode']) for group in item['sources'] for r in group['scenes']]
 assert len(keys)==len(set(keys))==160 and set(keys)=={(r['task'],r['episode']) for r in entries}
 assert sum(len(g['scenes']) for g in item['sources'] if g['role']=='fixed31_repair') in (0,31)
checks.append('composite_160_disjoint_129_plus31_or_verified160')
assert len([j for j in m['jobs'] if j.get('repair_of')])==14
assert sum(j['case']=='fm42cfg15' for j in m['jobs'])==4
assert c.scheduler_policy()['defer_main_rest'] and not c.scheduler_policy()['training_drain']['enabled'];checks.append('main_rest_deferred_and_training_not_started')
for j in m['jobs']:
 if j.get('expert_panel'):load_panel(j['expert_panel'],j['tasks'],j['episodes'])
checks.append('all_new_e0_grids_covered_by_fixed_source')
state=c.read(H/'runtime/state.json');live=[]
for n,r in state['jobs'].items():
 if r['status']=='RUNNING':
  found=c.live_attempt(Path(r['attempt_dir']));assert found and found['pid']==r['runner']['pid'] and c.same(found);live.append(dict(name=n,pid=found['pid'],gpu=r['gpu']))
checks.append('all_existing_gpu_runners_adoptable_unchanged')
expected=str(H/'runner_r3.py');v=dict(pid=12,ticks=34,uid=1007,argv=['setsid','nohup','python',expected],script=expected,state='R');orig=c.ident;c.ident=lambda pid:dict(v,argv=['python','-u',expected]);assert c.same(v);c.ident=orig;checks.append('new_runner_exec_transition_identity')
sources=[H/n for n in ['launch_r3.py','runner_r3.py','controller_r4.py','keeper_r5.py','e0_fixed_panel_contract_20261031.py','step_eval_fixed_panel_20261031.py','queue_revision_20261031_r1.json','E0_REPAIR_COMPOSITE_PLAN.json']]+[E/'eval/step_eval.py',E/'eval/eae_launch.py']
report=dict(status='PASS_CPU_ONLY',checks=checks,live_existing=live,source_sha256={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in sources},new_gpu_replay_performed=False)
with (D/'CPU_ACCEPTANCE.json').open('x') as f:json.dump(report,f,indent=2);f.write('\n')
print(json.dumps(dict(status=report['status'],checks=len(checks),live_runners=len(live),output=str(D/'CPU_ACCEPTANCE.json'))))
