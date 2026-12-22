import hashlib,importlib.util,json,sys
from pathlib import Path
D=Path(__file__).resolve().parent;sys.path.insert(0,str(D));import controller as c
m=json.loads((D/'REGISTRY.json').read_text());jobs=m['jobs'];assert len(jobs)==24 and len({j['name'] for j in jobs})==24
checks=['unique_24_jobs_16_FM_8_gated_drop']
for group in ('fm42','fm43','drop42'):
 own=[j for j in jobs if j['model_group']==group];assert {(j['guidance_scale'],j['kind']) for j in own}=={(scale,kind) for scale in (1.0,1.25,1.5,2.0) for kind in ('e0','e1')}
 assert len({j['checkpoint'] for j in own})==1
 for j in own:
  assert j['batch_id']==m['batch_id'] and j['machine']=='h20-4' and j['replicate']==0 and len(j['tasks'])*len(j['episodes'])==160
  if j['kind']=='e0':assert j['expert_panel']==own[0]['expert_panel']
checks.append('same_model_scales_fixed160_matched_batch')
order=sorted(jobs,key=lambda j:j['schedule_priority']);assert all(j['guidance_scale']==1 for j in order[:4]) and all(j['model_group']!='drop42' for j in order[:16]);checks.append('baseline_first_and_drop_after_original15_gate')
base=dict(pid=123,ticks=44,uid=1007,argv=['setsid','nohup','python',str(c.RUNNER)],script=str(c.RUNNER),state='R');old=c.identity
for label,updated,want in [('exec',dict(base,argv=['python','-u',str(c.RUNNER)]),True),('reuse',dict(base,ticks=45),False),('script',dict(base,argv=['python','other.py']),False),('zombie',dict(base,state='Z'),False)]:
 c.identity=lambda pid,v=updated:v;assert c.same(base)==want;checks.append('identity_'+label)
c.identity=old
assert len(m['original_drop15_gate'])==2
proof=dict(status='PASS_CPU_ONLY',checks=checks,source_sha256={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in [D/'controller.py',D/'runner.py',D/'launch_h204.py',D/'REGISTRY.json',D/'step_eval_fixed_panel_20261031.py',D/'e0_fixed_panel_contract_20261031.py']},gpu_evaluation_started=False)
with (D/'CPU_ACCEPTANCE.json').open('x') as f:json.dump(proof,f,indent=2);f.write('\n')
print(json.dumps(dict(status='PASS_CPU_ONLY',checks=len(checks))))
