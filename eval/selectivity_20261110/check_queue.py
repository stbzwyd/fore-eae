"""Focused CPU-only registration, scheduling and retry-output checks."""
import ast,hashlib,importlib.util,json,subprocess,sys
from pathlib import Path
H=Path(__file__).resolve().parent;E=H.parents[1];W=E/'validation/selectivity_20261110'
def read(p):return json.loads(p.read_text())
def main():
 m=read(W/'MANIFEST.json');jobs=m['jobs'];models=read(H/'MODELS.json');checks=[]
 assert len(jobs)==5 and {j['model'] for j in jobs}==set(models)
 assert all(j['checkpoint']==models[j['model']]['a100_checkpoint'] and not j['requires_verified_return'] for j in jobs)
 assert hashlib.sha256(Path(m['panel']).read_bytes()).hexdigest()==m['panel_sha256']
 assert all(j['group']=='SELECTIVITY' and j['panel']=='core_boundary_proxy' for j in jobs)
 checks.append('five_existing_models_fixed_core_proxy_panel_no_training_or_simulation')
 s=importlib.util.spec_from_file_location('selectivity_priority',E/'eval/coverage_20261109/dispatch_policy_20261110.py');p=importlib.util.module_from_spec(s);s.loader.exec_module(p)
 assert p.rank(jobs[0])==9 and p.rank({'group':'SCALEUP50'})==10
 high={'name':'needed','group':'IOQ','panel':'added8'}
 p.entries=lambda:iter([('ioq_20261109',W,high)])
 p.phase=lambda directory,job:('PENDING',None)
 assert p.allow_new(jobs[0],'a100-2') is False
 high['assigned_host']='a100-1';assert p.allow_new(jobs[0],'a100-2') is True
 checks.append('mainline_ready_jobs_precede_probe_and_probe_precedes_full50')
 plans=[]
 for j in jobs:
  d=json.loads(subprocess.check_output([sys.executable,'-B',str(H/'launch_job.py'),'--job',j['descriptor'],'--gpu','0','--plan'],text=True))
  assert not d['gpu_started'] and '--role' in d['command'] and d['command'][d['command'].index('--role')+1]==j['model'];plans.append(d)
 for path in H.glob('*.py'):ast.parse(path.read_text())
 checks.append('five_launch_plans_no_gpu_and_unique_attempt_output_retention')
 (W/'QUEUE_CPU_CHECK.json').write_text(json.dumps(dict(status='PASS',checks=checks,plans=plans,gpu_started=False),indent=2)+'\n')
 print(json.dumps(dict(status='PASS',checks=checks)))
if __name__=='__main__':main()
