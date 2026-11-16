import importlib.util,json,os,sys
from pathlib import Path
from protocol import W,H,read,sha,atomic
sys.path.insert(0,str(H))
m=read(W/'MANIFEST.json');assert len(m['jobs'])==19 and len(m['reused'])==5
for j in m['jobs']:
 d=read(j['descriptor']);assert d['episodes']==list(range(100)) and d['replicate']==1 and d['execute_steps']==50
 d.update(runtime=str(W/'cpu_runtime'),port=d['port_base']);p=W/'CPU_JOB.json';atomic(p,d);os.environ['FORE_REUSE50_JOB']=str(p)
 spec=importlib.util.spec_from_file_location('bigdiff_actual_common',H/'common50.py');module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module);module.source_check();assert len(module.selections('all'))==100
for j in m['reused']:
 s=read(j['summary']);assert s['complete'] and s['episodes']==100
 for r in s['rows']:
  row=read(r['path']);assert row['replicate']==1 and row['execute_steps']==50 and row['noise_contract']=='numpy_seedsequence_42_scene_episode_call_replicate_v1'
result=dict(status='PASS',checks=['19_new_5_reused','actual_source_check_all19','100_scenes_per_job','reuse_rows_rep1_contract','same_noise_formula'],manifest_sha256=sha(W/'MANIFEST.json'));atomic(W/'CPU_CHECK.json',result);print(result)
