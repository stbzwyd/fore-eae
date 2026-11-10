"""Register the matched-panel closure; existing manifests/results are immutable."""
import copy,hashlib,json
from pathlib import Path
E=Path(__file__).resolve().parents[2];H=Path(__file__).resolve().parent;W=E/'validation/closed_loop_20261110'
PY='/data/yandong.wang/workspace/shared/envs/openpi-fore-v2/bin/python'
CP=E/'checkpoints/pi05_aloha_full_base';BASE=E.parent/'20261019_pi05_control_confirmation/checkpoints/pi05_aloha_full_base/robotwin2_clean50x50_seed42_50k/30000'
MODELS={'B0':dict(checkpoint=str(BASE),service='plain',interface='raw_prefix'),
 'P9000':dict(checkpoint=str(CP/'pnext_20261107_plain_s42_to9000/9000'),service='coverage',interface='raw_prefix'),
 'bn9000':dict(checkpoint=str(CP/'bnext_20261106_fmonly_s42_to9000/9000'),service='coverage',interface='bottleneck'),
 'expanded_plain':dict(checkpoint=str(CP/'scaleup_20261104_plain_s42/9000'),service='coverage',interface='raw_prefix'),
 'expanded_bn':dict(checkpoint=str(CP/'scaleup_20261104_bottleneck_s42/9000'),service='coverage',interface='bottleneck'),
 'nocf_20261110_plain_s42':dict(checkpoint=str(CP/'nocf_20261110_plain_s42/9000'),service='coverage',interface='raw_prefix'),
 'nocf_20261110_bn_s42':dict(checkpoint=str(CP/'nocf_20261110_bn_s42/9000'),service='coverage',interface='bottleneck')}

def read(p):return json.loads(Path(p).read_text())
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def frozen(p,d):
 p.parent.mkdir(exist_ok=True,parents=True)
 if p.exists():
  if read(p)!=d:raise ValueError('Frozen differs: '+str(p))
 else:p.write_text(json.dumps(d,indent=2)+'\n')
def scene_contract(d):
 root=d.get('scene_panel')
 if not root:return None
 out={}
 for task in d.get('tasks',[]):
  p=Path(root)/(task+'.json')
  if not p.is_file():return None
  v=read(p);accepted=v.get('accepted',[])
  try:out[task]=[accepted[i] for i in d.get('episodes',[])]
  except IndexError:return None
 return out

def candidates():
 paths=set(E.glob('validation/*/descriptors/*.json'))|set(E.glob('eval/results/*/spec.json'))
 result=[]
 for p in sorted(paths):
  try:d=read(p)
  except (ValueError,OSError):continue
  out=d.get('out') or (str(p.parent) if p.name=='spec.json' else None)
  if not out:continue
  s=Path(out)/'summary.json'
  if not s.is_file():continue
  try:summary=read(s)
  except (ValueError,OSError):continue
  if summary.get('valid_complete',summary.get('complete',False)):result.append((p,d,s,summary))
 return result

def matching(d,items):
 matches=[]
 for p,v,s,summary in items:
  if v.get('checkpoint')!=d['checkpoint'] or v.get('replicate',0)!=d['replicate']:continue
  if sorted(v.get('tasks',[]))!=sorted(d['tasks']) or v.get('episodes')!=d['episodes']:continue
  if v.get('kind') not in ('e1',None) or v.get('arm')=='step':continue
  if v.get('task_config','demo_clean')!=d.get('task_config','demo_clean'):continue
  if v.get('condition','original')!=d.get('condition','original'):continue
  if v.get('execute',25)!=25 or scene_contract(v)!=scene_contract(d):continue
  if 'h20' in str(v.get('machine','')).lower():continue
  if summary.get('episodes')!=len(d['tasks'])*len(d['episodes']):continue
  matches.append(dict(descriptor=str(p),summary=str(s),actual_machine=v.get('machine','A100 original provenance'),status='REUSED_COMPLETE'))
 return matches

def main():
 if (W/'MANIFEST.json').exists():print(json.dumps({'status':'ALREADY_REGISTERED','counts':read(W/'MANIFEST.json')['counts']}));return
 plan=read(E/'validation/scaleup_20261104/EVAL_PLAN.json');held=plan['cf_unseen_tasks8'];sources={}
 # This is a new E1 use of the existing held8 expert-success scenes, not a claim
 # that the old fifty-task generation queue has already produced its panel.
 for task in held:
  origin=E/'validation/unseen_e0_20261106/scenes'/task/'panels'/(task+'.json');d=read(origin);candidate=plan['candidates'][task]
  assert d['complete'] and len(d['accepted'])==20
  assert all(candidate['first_seed']<=row['seed']<candidate['first_seed']+candidate['candidate_count'] for row in d['accepted'])
  dest=W/'held160/panels'/(task+'.json');dest.parent.mkdir(parents=True,exist_ok=True)
  if dest.exists():assert dest.read_bytes()==origin.read_bytes()
  else:dest.write_bytes(origin.read_bytes())
  sources[task]=dict(source=str(origin),sha256=sha(origin),target=str(dest),candidate_seed_range=candidate)
 frozen(W/'held160/MANIFEST.json',dict(status='FROZEN_COMPLETE',tasks=held,scenes=160,panels=sources,
  plan=str(E/'validation/scaleup_20261104/EVAL_PLAN.json'),plan_sha256=sha(E/'validation/scaleup_20261104/EVAL_PLAN.json'),
  source='Existing held8 E0 expert-success scene JSON reused byte-for-byte for new original-instruction E1 rollouts',
  policy_based_selection=False,not_an_existing_completed_50task_panel=True,noise_replicate=0))
 items=candidates();jobs=[];reused=[];audit=[];core=E/'validation/p_continue_20261107/descriptors/pnext_20261107_9000_e1_r0.json';pm=read(E/'validation/p_continue_20261107/MANIFEST.json')
 def add(model,panel,template,task=None,condition=None):
  d=copy.deepcopy(read(template));name=f'closed1110_{model}__{panel}'+('_'+task if task else '')+('_'+condition if condition else '')+'_r0'
  d.update(MODELS[model]);d.update(name=name,case=model,model=model,model_group='CLOSED_LOOP',training_seed=42,
   out=str(W/'results'/model/name),batch_id='closed_loop_20261110_'+panel,machine='a100-2',replicate=0,
   coverage_group='CLOSED_LOOP',coverage_panel='held8' if panel=='held8_r0' else panel,held8_locked=False,
   query_count=32 if d['interface']=='bottleneck' else 0,query_count_for_service=32,
   total_training_updates=30000 if model=='B0' else 10000,stage_training_updates=30000 if model=='B0' else 9000,
   port_base=51000+len(jobs)*60,gpu_count=1,gpus_per_job=1,sims_per_gpu=1,max_retries=0,
   template_source=str(template),template_sha256=sha(template),
   comparison_protocol='Matched frozen scenes/noise; actual host retained. Not RoboTwin official 50x100.',
   closure_panel=panel,condition=condition or 'original',execute=25)
  for k in ['checkpoint_evidence','source_original_job','reference_P','requires','gpu','source_checkpoint','server_wrapper','server_route']:d.pop(k,None)
  if panel=='held160':d.update(tasks=held,episodes=list(range(20)),scene_panel=str(W/'held160/panels'),scene_manifest=str(W/'held160/MANIFEST.json'),scene_manifest_sha256=sha(W/'held160/MANIFEST.json'),task_config='demo_clean',panel='held160',kind='e1')
  if panel=='blank80':d['service']='scale' # Native scale server preserves the existing language-intervention wrapper.
  d['purpose']={'core160':'R2 no-CF starting point' if model=='B0' else 'R1 no-CF execution matched control','hard3':'R1 clean continuation versus CF cause of hard-task loss','held160':'Original-task execution on CF-unseen tasks; matched E1 panel','blank80':'R1 language dependence under original/empty task instruction','held8_r0':'R1 CF-free following reference; no configuration selection'}[panel]
  match=matching(d,items) if d['kind']=='e1' else []
  if match:reused.append(dict(name=name,model=model,panel=panel,**match[0]));return
  if model=='B0' and panel=='core160':audit.append(dict(model=model,panel=panel,result='NO_EXACT_COMPLETE_MATCH',candidate_count=len(items)))
  path=W/'descriptors'/(name+'.json');frozen(path,d)
  rank=1 if model=='B0' and panel=='core160' else 2 if model.startswith('nocf_') and panel in ('core160','hard3') else 3 if panel=='held160' else 9
  jobs.append(dict(name=name,model=model,group='CLOSED_LOOP',panel=panel,kind=d['kind'],purpose=d['purpose'],priority=[rank,len(jobs)],
   descriptor=str(path),checkpoint=d['checkpoint'],assigned_host='a100-2',requires_verified_return=model.startswith('nocf_'),
   verified_receipt=str(E/'transfers/coverage_return_20261109/jobs'/model/'VERIFIED.json'),summary=str(Path(d['out'])/'summary.json'),
   command=[PY,'-B','-u',str(H/'launch_job.py'),'--job',str(path),'--gpu','{gpu}']))
 add('B0','core160',core)
 for model in list(MODELS)[:5]:add(model,'held160',core)
 for model in list(MODELS)[5:]:
  add(model,'core160',core)
  for task in ['beat_block_hammer','blocks_ranking_size','move_can_pot']:
   entry=next(j for j in pm['jobs'] if j['name']=='pnext_20261107_9000_hard_'+task);add(model,'hard3',Path(entry['descriptor']),task=task)
  add(model,'held160',core)
  for condition in ['original','empty']:add(model,'blank80',E/f'validation/p_continue_20261107/descriptors/idle1108_blank_P9000_{condition}.json',condition=condition)
  for task in held:add(model,'held8_r0',E/f'validation/unseen_e0_20261106/descriptors/unseen1106_P_{task}_r0.json',task=task)
 frozen(W/'REUSE_AUDIT.json',dict(complete_candidates=len(items),reused=reused,checks=audit,
   fifty_task_fresh_scenes_exists=(E/'validation/scaleup_20261104/fresh_scenes').exists(),no_new_scene_generation=True))
 frozen(W/'MANIFEST.json',dict(protocol='closed_loop_20261110_matched_panels_v1',jobs=jobs,reused_complete=reused,models=MODELS,
   counts=dict(active=len(jobs),reused=len(reused),registered_total=len(jobs)+len(reused)),
   authorizations=['claude-overall-review-20261110','claude-r1-both-h202-20261110','claude-e1-scope-fix-20261110'],
   host='a100-2',full50_remains_low_priority=True,held160_source=str(W/'held160/MANIFEST.json')))
 print(json.dumps(dict(status='REGISTERED',jobs=len(jobs),reused=len(reused),B0core_new=not any(r['model']=='B0' and r['panel']=='core160' for r in reused))))
if __name__=='__main__':main()
