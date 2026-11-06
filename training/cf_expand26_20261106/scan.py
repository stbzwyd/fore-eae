"""CPU coverage scan of the26 additional tasks, using existing training annotations."""
from pathlib import Path
import collections,datetime,json,sys
HERE=Path(__file__).resolve().parent;E=HERE.parents[1];W=E/'validation/cf_expand26_20261106'
sys.path.insert(0,str(E/'eval'))
import step_captions,cf_expert

def main():
 plan=json.loads((E/'validation/scaleup_20261104/EVAL_PLAN.json').read_text())
 tasks=sorted(set(plan['tasks50'])-set(plan['cf_train_tasks16'])-set(plan['cf_unseen_tasks8']))
 assert len(tasks)==26
 rows=[]
 for task in tasks:
  path=E/'eval/step_annotations/clean50'/(task+'.json');episodes=json.loads(path.read_text())['episodes'];counts=collections.Counter();reasons=collections.Counter();examples=[];errors=[]
  for ep in episodes:
   if not ep.get('success'):continue
   try:
    steps=step_captions.Episode(task,ep).steps();objects=[o for o in ep['actors'] if o not in step_captions.SCENERY]
    for k,step in enumerate(steps):
     held,last=cf_expert.held_before(steps,k)
     for c in step['counterfactuals']:
      kind=c['kind']
      if kind not in ('arm','object','motion'):continue
      counts[kind+'_text_candidates']+=1
      if kind=='motion':continue
      label,detail=cf_expert.plan_variant(step,ep['steps'][k]['primitives'],c['frames'],held,last,objects)
      checkable=any(f['verb'] in ('grasp','hover','place','move_onto') for f in c['frames'])
      if label=='execute' and checkable:
       counts[kind+'_supported_checked']+=1
       if len(examples)<4:examples.append(dict(episode=ep['episode'],step=k,kind=kind,caption=c['caption']))
      else:reasons[kind+':'+(label if label!='execute' else 'no_semantic_checker')+':'+(str(detail) if label!='execute' else ','.join(f['verb'] for f in c['frames']))]+=1
   except Exception as ex:errors.append(dict(episode=ep.get('episode'),error=repr(ex)))
  supported=sum(counts[k+'_supported_checked'] for k in ['arm','object'])
  rows.append(dict(task=task,annotation=str(path),training_annotation_episodes=len(episodes),counts=dict(counts),ready_for_private_probe=bool(supported),state='SUPPORTED_CANDIDATE_NOT_YET_FEASIBLE' if supported else 'NEEDS_RECIPE_OR_CHECKER',reasons=dict(reasons),examples=examples,annotation_errors=errors))
 value=dict(utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),scope='Remaining26, excluding existingCFtrain16 and frozenCF-unseen8',heldout_tasks=plan['cf_unseen_tasks8'],tasks=rows,note='Static eligibility only. No feasibility or follow label until private-scene expert execution. Motion text candidates are not motion demonstrations; current generic expert only collects arm/object.')
 W.mkdir(exist_ok=True,parents=True);(W/'SCAN.json').write_text(json.dumps(value,indent=2)+'\n')
 md=['# 剩余26任务CF支持情况（CPU初查）','','根据已有基础训练示范的primitive/字幕及当前cf_expert.plan_variant判定。候选不等于物理可行；必须在新私有场景执行验证。预留8任务不进入训练。','','|任务|换手候选（可执行且有判据）|换物体候选（可执行且有判据）|下一步|','|---|---|---|---|']
 for r in rows:md.append('|'+r['task']+'|'+str(r['counts'].get('arm_supported_checked',0))+'|'+str(r['counts'].get('object_supported_checked',0))+'|'+('新私有场景试采' if r['ready_for_private_probe'] else '需补recipe/判据，不能称物理不可行')+'|')
 (W/'SCAN.md').write_text('\n'.join(md)+'\n');print(json.dumps(dict(tasks=len(rows),ready=[r['task'] for r in rows if r['ready_for_private_probe']],needs_recipe=[r['task'] for r in rows if not r['ready_for_private_probe']],annotation_errors=sum(len(r['annotation_errors']) for r in rows)),ensure_ascii=False))
if __name__=='__main__':main()
