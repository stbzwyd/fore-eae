"""Three focused checks: protocol reuse, paired placement, native execution loop."""
import ast,hashlib,importlib.util,json,subprocess,sys
from pathlib import Path
H=Path(__file__).resolve().parent;E=H.parents[1];W=E/'validation/scaleup50_reuse_20261110';B=E.parent/'20261019_pi05_control_confirmation/evaluation/checkpoint030000_all50'
def read(p):return json.loads(p.read_text())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def main():
 m=read(W/'MANIFEST.json');jobs=m['jobs'];old=read(B/'official_eval_contract.json');checks=[]
 assert len(jobs)==100 and len({j['task'] for j in jobs})==50
 for task in old['terminal_tasks']:
  pair=[j for j in jobs if j['task']==task];assert len(pair)==2 and len({j['assigned_host'] for j in pair})==1
  for j in pair:
   d=read(Path(j['descriptor']));assert d['scene_panel']==old['panels'][task] and d['execute_steps']==50 and d['denoise_steps']==10 and d['noise_contract']==old['noise_contract']
 assert read(W/'BASELINE_REUSE.json')['successes']==709
 checks.append('100_jobs_exact_1000_historical_scenes_text_noise_and_execute50_paired_per_task_host')
 original=(B/'run_official.py').read_text();current=(H/'worker.py').read_text()
 start='                    images=[np.asarray';end="                atomic(out/'result.json',row)"
 assert original[original.index(start):original.index(end)]==current[current.index(start):current.index(end)]
 assert 'for action in actions:' in current and 'index%16' not in current
 server=(H/'serve.py').read_text();assert 'Adapter(policy)' in server and "sample_kwargs={'num_steps':10}" in server
 norms={}
 for j in jobs[::2]+jobs[1:2]:
  path=Path(j['checkpoint'])/'assets/fore/robotwin2_clean50x50_official_pi05/norm_stats.json';norms[j['model']]=sha(path)
 norms['B0']=read(B/'official_registration.json')['norm_stats_sha256']
 assert len(set(norms.values()))==1,'Normalization changed; report before dispatch'
 checks.append('native_input_inference_execute_trace_video_loop_byte_identical_and_all_norms_equal')
 s=importlib.util.spec_from_file_location('hist50_priority',E/'eval/coverage_20261109/dispatch_policy_20261110.py');p=importlib.util.module_from_spec(s);s.loader.exec_module(p)
 assert p.rank(jobs[0])==8.5 and p.rank({'group':'SELECTIVITY'})==9
 for j in jobs[:2]:
  d=json.loads(subprocess.check_output([sys.executable,'-B',str(H/'launch_job.py'),'--job',j['descriptor'],'--gpu','0','--plan'],text=True));assert not d['gpu_started'] and d['execute_steps']==50
 for path in H.glob('*.py'):ast.parse(path.read_text())
 src=(H/'controller.py').read_text();f=ast.parse(src);fn=next(n for n in f.body if isinstance(n,ast.FunctionDef) and n.name=='first_ready')
 assert not any(isinstance(n,ast.Constant) and n.value=='success' for n in ast.walk(fn))
 assert "WAIT_FIRST_EPISODE" in src
 checks.append('native_launch_plan_priority_and_first_episode_technical_gate_never_success_gate')
 receipt=dict(status='PASS',checks=checks,norm_sha256=norms,gpu_started=False,baseline_only_historical_reuse=True,
  historical_functions={str(B/name):sha(B/name) for name in ['official_adapter.py','run_native.py','physical_trace_official.py','official_audit.py']})
 (W/'CPU_CHECK.json').write_text(json.dumps(receipt,indent=2)+'\n');print(json.dumps({'status':'PASS','checks':checks}))
if __name__=='__main__':main()
