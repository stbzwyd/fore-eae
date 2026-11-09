"""Small queue-contract checks; no GPU or model import."""
import importlib.util,json
from pathlib import Path
E=Path(__file__).resolve().parents[2];H=Path(__file__).resolve().parent;W=E/'validation/ioq_20261109'
def load(name,p):
 s=importlib.util.spec_from_file_location(name,p);m=importlib.util.module_from_spec(s);s.loader.exec_module(m);return m
r=load('ioq_register',H/'register.py');l=load('ioq_route',H/'launch_job.py');c=load('ioq_controller',H/'controller.py');t=load('ioq_return',E/'transfers/coverage_return_20261109/watch.py')
m=r.read(W/'MANIFEST.json');checks={}
assert len(m['jobs'])==51 and len(m['locked_final_report'])==8
assert len([j for j in m['jobs'] if j['panel']=='added8'])==48
assert all(j['panel']!='held8' and j['model'] in ('P9000','bn9000',r.IOQ) for j in m['jobs'])
assert all(x['stage_steps']==4000 for x in m['reference4000']) and len(m['reference4000'])==32 and not m['reused_complete']
checks['panels_and_4k_not_reused_as_9k']='PASS'
for j in m['jobs']:
 d=r.read(j['descriptor']);old=r.read(d['template_source'])
 assert all(d.get(k)==old.get(k) for k in r.FIELDS if k!='replicate')
 assert d['replicate']==old['replicate']
 if j['model']==r.IOQ:
  argv=['python',str(E/'eval/hard_pool_20261105/serve.py'),'--hard-service','craft','--checkpoint',j['checkpoint'],'--interface','bottleneck']
  z=l.route(argv,d);assert str(l.SERVICE) in z and '--hard-service' not in z and '--interface' not in z
 else:assert l.route(['python','eae_serve.py'],d)==['python','eae_serve.py']
checks['same_scenes_experts_commands_noise_service_route']='PASS'
for host in ('a100-1','a100-3'):
 assert c.capacity_rule(host,True,False,True)=='WAIT_CURVEALL_WHOLE_HOST'
assert c.capacity_rule('a100-2',True,False,False)=='WAIT_CURVEALL_WHOLE_HOST'
assert c.capacity_rule('a100-2',True,False,True).startswith('ALLOW')
assert c.capacity_rule('a100-1',True,True,False).startswith('ALLOW')
assert c.capacity_rule('a100-1',False,False,False).startswith('ALLOW')
assert c.b.__file__==str(H/'controller.py')
checks['drain_respects_whole_host_and_foreign_gpu_exception']='PASS'
policy=r.read(E/'validation/coverage_drain_20261109/POLICY.json');rule=next(x for x in policy['keep'] if x['scope']=='ioq')
assert set(rule['names'])=={j['name'] for j in m['jobs']}
assert not any(x['scope']=='unseen_added8' for x in policy['keep'])
job={'name':r.IOQ,'group':'IOQ','model':'bottleneck','query_count':32,'seed':42,'eval_panels':['added8_r0','added8_r1','old_dev_e0_r0','old_dev_e0_r1','core160_e1']}
event=dict(status='EVAL_READY',name=r.IOQ,group='IOQ',model='bottleneck',query_count=32,training_seed=42,stage_steps=9000,total_steps=10000,panels=job['eval_panels'],held8_locked=True,source_host=next(iter(t.HOSTS)),checkpoint=str(t.expected_checkpoint(r.IOQ)))
t.validate_event(event,job)
try:t.validate_event(dict(event,held8_locked=False),job)
except ValueError:pass
else:raise AssertionError('held8 lock unexpectedly accepted')
checks['exact_whitelist_and_one_existing_verified_return_chain']='PASS'
out=dict(status='PASS',checks=checks,counts=m['counts'],gpu_started=False,held8_automatic_jobs=0)
(W/'CPU_CHECK.json').write_text(json.dumps(out,indent=2)+'\n');print(json.dumps(out))
