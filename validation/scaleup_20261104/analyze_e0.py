"""E0 v1.1 with new task-local B0 calibration and explicit new CF feasibility.
Uses unchanged predicates. Each noise repeat is a separate paired report.
"""
import argparse,collections,hashlib,json,sys
from pathlib import Path
HERE=Path(__file__).resolve().parent;E=HERE.parents[1];sys.path.insert(0,str(E/'eval'))
from e0_cohorts import exposure_manifest, grouped_report, format_groups, mark_support

def link_task(view,name,task,target):
 dst=view/'results'/name/task;dst.parent.mkdir(parents=True,exist_ok=True);target=Path(target).resolve()
 if dst.exists():
  if dst.resolve()!=target:raise ValueError('Existing analysis view points elsewhere')
 else:dst.symlink_to(target,target_is_directory=True)

def main():
 p=argparse.ArgumentParser();p.add_argument('--jobs',type=Path,required=True);p.add_argument('--models',required=True);p.add_argument('--replicate',type=int,choices=[0,1],required=True);p.add_argument('--cf-root',type=Path,required=True);p.add_argument('--calibration-root',type=Path,required=True,help='Combined B0 step-only results root with task/episode/result.json');p.add_argument('--output',type=Path,required=True);a=p.parse_args();out=a.output.resolve();out.mkdir(parents=True,exist_ok=True);view=out/'input_view';names=a.models.split(',');index=json.loads(a.jobs.read_text());selected=[]
 for entry in index['jobs']:
  job=json.loads(Path(entry['job']).read_text())
  if job['kind']=='e0' and job['case']in names and job['replicate']==a.replicate:
   for task in job['tasks']:link_task(view,job['case'],task,Path(job['out'])/task)
   selected.append(job)
 if not selected:raise ValueError('No selected model/noise jobs')
 identities={(j['machine'],j['batch_id'],j['scene_manifest_sha256'])for j in selected}
 if len(identities)!=1:raise ValueError('Report requires one machine/batch/frozen scene manifest; split cross-machine or cross-batch jobs')
 for task in {t for j in selected for t in j['tasks']}:
  source=a.calibration_root/task
  if source.exists():link_task(view,'b0_calibration',task,source)
 import e0_v11 as v11
 import cf_expert_report
 v11.HERE=view;v11.OUT=out;v11.BASELINE='b0_calibration'
 thresholds=v11.calibration();p90={t:v['p90']for t,v in thresholds['tasks'].items()};expert={};counts=collections.Counter()
 for source in sorted(a.cf_root.glob('*/episode*/result.json')):
  result=json.loads(source.read_text())
  for row in result.get('rows',[]):
   if row['kind']in ('arm','object'):
    value=cf_expert_report.outcome(row);expert[result['task'],result['episode'],row['step'],row['caption']]=value;counts[value]+=1
 loaded=[v11.load(name,expert,p90)for name in names]
 # A shared key is insufficient if an interrupted/bad source changed its instruction.
 # Keep its evidence, but exclude that row from every arm instead of pairing different treatments.
 common=set.intersection(*(set(x[0])for x in loaded));mismatches=[]
 for key in sorted(common):
  signatures=[(x[0][key]['row']['instruction'],x[0][key]['row']['frames'],x[0][key]['row'].get('instruction_frames'))for x in loaded]
  if any(s!=signatures[0]for s in signatures[1:]):mismatches.append(key)
 for arm,diagnostic in loaded:
  diagnostic['excluded_instruction_mismatches']=mismatches
  for key in mismatches:arm.pop(key)
 report=v11.build_report(names,[x[0]for x in loaded],[x[1]for x in loaded],thresholds,False)
 for cell in report['cells'].values():mark_support(cell)
 tasks={t for j in selected for t in j['tasks']};report['scaleup_protocol']=dict(replicate=a.replicate,independent_noise_repeats_not_extra_scenes=True,new_calibration_root=str(a.calibration_root),missing_task_p90=sorted(tasks-set(p90)),missing_p90_metric_is_none_not_zero=True,new_cf_root=str(a.cf_root),cf_outcomes=dict(counts),old_dev8_EXPERT_RUN_used=False,unjudged_motion_excluded=True,scene_manifest_hashes=sorted({j['scene_manifest_sha256']for j in selected}),machine_batch_manifest=list(next(iter(identities))),excluded_instruction_mismatches=mismatches)
 v11.exclusive_json(out/'REPORT.json',report)
 with (out/'REPORT.txt').open('x')as f:f.write(v11.format_report(report))
 plan=json.loads((HERE/'EVAL_PLAN.json').read_text());exposure=exposure_manifest(plan)
 grouped=grouped_report(v11,names,[x[0]for x in loaded],[x[1]for x in loaded],thresholds,plan,exposure)
 grouped['scaleup_protocol']=report['scaleup_protocol'];v11.exclusive_json(out/'GROUP_REPORT.json',grouped)
 with(out/'GROUP_REPORT.md').open('x')as f:f.write(format_groups(grouped))
 # Candidate/expert support is useful even while some feasibility workers are pending.
 from report_e0_support import build_support,format_support
 scene_root=Path(selected[0]['scene_manifest']).parent
 support=build_support(scene_root,a.cf_root,plan);v11.exclusive_json(out/'SUPPORT.json',support)
 with(out/'SUPPORT.md').open('x')as f:f.write(format_support(support))
 print(json.dumps({'report':str(out/'REPORT.json'),'paired':report['paired'],'missing_p90_tasks':sorted(tasks-set(p90)),'cf_outcomes':dict(counts)}))
if __name__=='__main__':main()
