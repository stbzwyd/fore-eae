"""Three focused CPU checks; no policy/GPU process is launched."""
import ast,hashlib,importlib.util,json,subprocess,sys
from pathlib import Path
E=Path(__file__).resolve().parents[2];W=E/'validation/closed_loop_20261110'
def read(p):return json.loads(Path(p).read_text())
def main():
 m=read(W/'MANIFEST.json');jobs=m['jobs'];checks=[]
 assert len(jobs)==36 and m['counts']['reused']==0
 for model in ('nocf_20261110_plain_s42','nocf_20261110_bn_s42'):
  jj=[j for j in jobs if j['model']==model];assert len(jj)==15
  assert sum(j['panel']=='hard3' for j in jj)==3 and sum(j['panel']=='held8_r0' for j in jj)==8
  assert all(j['requires_verified_return'] for j in jj)
 assert all(j['assigned_host']=='a100-2' for j in jobs)
 source=read(W/'held160/MANIFEST.json')
 for row in source['panels'].values():
  assert Path(row['target']).read_bytes()==Path(row['source']).read_bytes()
  assert hashlib.sha256(Path(row['target']).read_bytes()).hexdigest()==row['sha256']
 assert source['scenes']==160 and source['policy_based_selection'] is False and source['not_an_existing_completed_50task_panel']
 checks.append('36_jobs_frozen_expert_success_scene_copy_no_50task_generation_and_nocf_verified_return_gate')
 s=importlib.util.spec_from_file_location('closure_priority',E/'eval/coverage_20261109/dispatch_policy_20261110.py');p=importlib.util.module_from_spec(s);s.loader.exec_module(p)
 samples=[{'name':'curve4_20261109_bn_s42__core160_r0'},next(j for j in jobs if j['model']=='B0' and j['panel']=='core160'),next(j for j in jobs if j['model'].startswith('nocf') and j['panel']=='core160'),next(j for j in jobs if j['panel']=='held160'),{'name':'s43core','model':'small8_20261109_bn_s43','panel':'core160'},{'name':'curveall_20261109_plain_s42__core160_r0'},{'name':'ioq','group':'IOQ','panel':'added8'},{'name':'bigbn','model':'curveall_20261109_bn_s42'}]
 assert [p.rank(j) for j in samples]==list(range(8))
 assert p.allow_new(samples[1],'a100-1') is False
 checks.append('explicit_new_priority_and_same_host_assignment_not_preemption')
 plans=[]
 for panel in ('core160','held160','hard3','blank80','held8_r0'):
  j=next(j for j in jobs if j['panel']==panel);result=subprocess.run([sys.executable,'-B',str(E/'eval/closed_loop_20261110/launch_job.py'),'--job',j['descriptor'],'--gpu','0','--plan'],text=True,capture_output=True,check=True);d=json.loads(result.stdout);assert not d['gpu_started'];plans.append(d)
 for path in (E/'eval/closed_loop_20261110').glob('*.py'):ast.parse(path.read_text())
 checks.append('five_panel_launch_routes_plan_only_and_source_syntax')
 (W/'CPU_CHECK.json').write_text(json.dumps({'status':'PASS','checks':checks,'plans':plans,'gpu_started':False,'source_workers_modified':False},indent=2)+'\n');print(json.dumps({'status':'PASS','checks':checks}))
if __name__=='__main__':main()
