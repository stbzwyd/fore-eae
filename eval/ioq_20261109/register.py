"""Register IOQ development comparison; held8 remains locked for one final report."""
from pathlib import Path
import copy,hashlib,json
E=Path(__file__).resolve().parents[2];H=Path(__file__).resolve().parent;W=E/'validation/ioq_20261109'
PY='/data/yandong.wang/workspace/shared/envs/openpi-fore-v2/bin/python'
IOQ='ioq_20261109_bn32_s42'
CP=E/'checkpoints/pi05_aloha_full_base'
MODELS={'P9000':dict(checkpoint=str(CP/'pnext_20261107_plain_s42_to9000/9000'),service='scale',interface='raw_prefix'),
        'bn9000':dict(checkpoint=str(CP/'bnext_20261106_fmonly_s42_to9000/9000'),service='craft',interface='bottleneck'),
        IOQ:dict(checkpoint=str(CP/IOQ/'9000'),service='ioq',interface='bottleneck')}
FIELDS=('kind','tasks','episodes','replicate','scene_panel','scene_manifest_sha256','expert_panel','conditions')
def read(p):return json.loads(Path(p).read_text())
def frozen(p,v):
 p.parent.mkdir(parents=True,exist_ok=True)
 if p.exists():
  if read(p)!=v:raise ValueError('Existing frozen descriptor differs: '+str(p))
 else:p.write_text(json.dumps(v,indent=2)+'\n')
def complete(p):
 if not p.is_file():return False
 s=read(p);return s.get('valid_complete',s.get('complete',False))
def same(a,b):return all(a.get(k)==b.get(k) for k in FIELDS) and a.get('checkpoint')==b.get('checkpoint')
def main():
 if (W/'MANIFEST.json').exists():
  print(json.dumps({'status':'ALREADY_REGISTERED','counts':read(W/'MANIFEST.json')['counts']}));return
 plan=read(E/'validation/scaleup_20261104/EVAL_PLAN.json');added=plan['cf_train_tasks16'][8:]
 candidates=[]
 for p in (E/'validation').glob('*/descriptors/*.json'):
  try:d=read(p)
  except (ValueError,OSError):continue
  if d.get('checkpoint') in [MODELS[x]['checkpoint'] for x in ('P9000','bn9000')]:candidates.append((p,d))
 jobs=[];reused=[];locked=[];templates={}
 def add(model,panel,task,rep,template,lock=False):
  d=copy.deepcopy(read(template));d.update(MODELS[model]);suffix=f'{panel}_{task}_r{rep}' if task else f'{panel}_r{rep}'
  name=f'ioq1109_{model}__{suffix}';purpose=('IOQ vs same-step P/bottleneck on added8; development interpretation' if panel=='added8' else 'Preserve original instruction execution and whole-task ability' if panel!='held8' else 'Final held-out report only; no development selection')
  d.update(name=name,case=model,model_group='IOQ_COMPARISON',training_seed=42,replicate=rep,out=str(W/'results'/model/name),
      batch_id='ioq_20261109_'+panel+'_frozen_a100',machine='a100_cluster',ioq_panel=panel,coverage_group='IOQ',coverage_panel=panel,held8_locked=lock,
      total_training_updates=10000,stage_training_updates=9000,port_base=55000+(len(jobs)+len(locked))*50,
      gpu_count=1,gpus_per_job=1,sims_per_gpu=1,max_retries=0,purpose=purpose,
      template_source=str(template),template_sha256=hashlib.sha256(template.read_bytes()).hexdigest(),
      comparison_protocol='Identical frozen template scenes, experts, commands, episodes and noise; actual host retained')
  for k in ('checkpoint_evidence','source_original_job','reference_P','requires','gpu'):d.pop(k,None)
  path=W/('locked_descriptors' if lock else 'descriptors')/(name+'.json');frozen(path,d)
  templates[str(template)]=d['template_sha256']
  if lock:locked.append({'name':name,'descriptor':str(path),'status':'LOCKED_FINAL_REPORT','automatic_dispatch':False});return
  matches=[(p,x) for p,x in candidates if same(x,d) and complete(Path(x['out'])/'summary.json')]
  if matches:
   p,x=matches[0];reused.append(dict(name=name,model=model,panel=panel,descriptor=str(p),summary=str(Path(x['out'])/'summary.json'),reason='Exact checkpoint/scenes/episodes/conditions/noise match; complete result reused'));return
  jobs.append(dict(name=name,model=model,group='IOQ',panel=panel,kind=d['kind'],purpose=purpose,
      priority=[0 if panel=='added8' else 1,len(jobs)],descriptor=str(path),checkpoint=d['checkpoint'],
      requires_verified_return=model==IOQ,verified_receipt=str(E/'transfers/coverage_return_20261109/jobs'/IOQ/'VERIFIED.json'),
      summary=str(Path(d['out'])/'summary.json'),command=[PY,'-B','-u',str(H/'launch_job.py'),'--job',str(path),'--gpu','{gpu}']))
 for task in added:
  for rep in (0,1):
   template=E/'validation/added8_e0_20261106/descriptors'/f'unseen1106_P_{task}_r{rep}.json'
   for model in MODELS:add(model,'added8',task,rep,template)
 for rep in (0,1):add(IOQ,'old_dev',None,rep,E/'validation/p_continue_20261107/descriptors'/f'pnext_20261107_9000_e0_r{rep}.json')
 add(IOQ,'core160',None,0,E/'validation/p_continue_20261107/descriptors/pnext_20261107_9000_e1_r0.json')
 for task in plan['cf_unseen_tasks8']:add(IOQ,'held8',task,0,E/'validation/unseen_e0_20261106/descriptors'/f'unseen1106_P_{task}_r0.json',True)
 # Existing 4000-step added8 results are references, never duplicate jobs.
 references=[]
 for model in ('P','bn42'):
  for p in sorted((E/'validation/added8_e0_20261106/descriptors').glob(f'unseen1106_{model}_*.json')):
   d=read(p);s=Path(d['out'])/'summary.json'
   if complete(s):references.append(dict(model=model,stage_steps=4000,descriptor=str(p),summary=str(s),replicate=d['replicate'],tasks=d['tasks']))
 assert len(jobs)+len(reused)==51 and len(locked)==8
 manifest=dict(protocol='ioq_20261109_fixed_added8_selection_v1',authorization='claude-ioq-arm-20261109',jobs=jobs,reused_complete=reused,
    reference4000=references,locked_final_report=locked,reference_templates_sha256=templates,models=MODELS,
    counts=dict(active_jobs=len(jobs),reused9000=len(reused),reference4000=len(references),held8_locked=8),
    held8_policy='No held8 job is in the dispatch manifest. Unlock requires a final configuration/report decision.')
 frozen(W/'MANIFEST.json',manifest)
 policy=read(E/'validation/coverage_drain_20261109/POLICY.json')
 rule=dict(scope='ioq',hosts=['a100-1','a100-2','a100-3'],names=[j['name'] for j in jobs])
 policy['keep']=[r for r in policy['keep'] if r['scope']!='ioq']+[rule]
 p=E/'validation/coverage_drain_20261109/POLICY.json';tmp=p.with_suffix('.ioq.tmp');tmp.write_text(json.dumps(policy,indent=2)+'\n');tmp.replace(p)
 print(json.dumps({'status':'REGISTERED','counts':manifest['counts'],'baseline_existing_descriptors_checked':len(candidates)}))
if __name__=='__main__':main()
