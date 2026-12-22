import ast,hashlib,importlib.util,os,json,tempfile
from pathlib import Path
import numpy as np
from protocol import W,H,read,sha,atomic
from repeat_noise import noise
m=read(W/'ACTIVE_MANIFEST.json');checks={}
checks['selected5_bn_jobs']=len(m['tasks'])==5 and len(m['jobs'])==5 and all(j['model']=='expanded_bn' for j in m['jobs'])
checks['unique_names']=len({j['name'] for j in m['jobs']})==5
checks['syntax']=True
for p in H.glob('*.py'):ast.parse(p.read_text())
checks['contract']=True
for j in m['jobs']:
 d=read(j['descriptor']);c=read(d['historical_contract']);assert sha(d['historical_contract'])==d['historical_contract_sha256'];assert d['episodes']==list(range(100));assert d['replicate']==1 and d['execute_steps']==50 and d['denoise_steps']==10
 assert (Path(j['checkpoint'])/'params/_METADATA').exists();assert d['scene_panel']==c['panels'][j['task']]
 if j['model']=='B0':assert d['interface']=='base' and d['step']==30000
checks['actual_source_check']=True
for j in m['jobs']:
 d=read(j['descriptor']);d.update(runtime=str(W/'cpu_runtime'),port=d['port_base']);p=W/'CPU_JOB.json';atomic(p,d);os.environ['FORE_REUSE50_JOB']=str(p)
 spec=importlib.util.spec_from_file_location('repeat_common_check',H/'common50.py');module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module);module.source_check();assert len(module.selections('all'))==100
checks['new_noise']=not np.array_equal(noise(100,0,0),np.random.default_rng(np.random.SeedSequence([42,100,0,0])).standard_normal((50,32)).astype(np.float32))
checks['noise_matches_eae_rep1']=np.array_equal(noise(100,0,0),np.random.default_rng(np.random.SeedSequence([42,100,0,0,1])).standard_normal((50,32)).astype(np.float32))
checks['audit_uses_repeat_noise']='official_audit.noise = noise' in (H/'worker.py').read_text()
checks['no_old_result_reuse']='reuse_first20' not in (H/'protocol.py').read_text()
assert all(checks.values()),checks
atomic(W/'CPU_CHECK.json',dict(status='PASS',checks=checks,manifest_sha256=sha(W/'MANIFEST.json')));print(checks)
