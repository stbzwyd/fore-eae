"""Frozen P9000 benchmark jobs, plus matching bn9000 held-task/variant jobs."""
from pathlib import Path
import copy,json,hashlib,datetime
E=Path(__file__).resolve().parents[2];H=Path(__file__).resolve().parent;W=E/'validation/p_continue_20261107';W.mkdir(exist_ok=True,parents=True)
PY='/data/yandong.wang/workspace/shared/envs/openpi-fore-v2/bin/python'
P9=E/'checkpoints/pi05_aloha_full_base/pnext_20261107_plain_s42_to9000/9000';B9=E/'checkpoints/pi05_aloha_full_base/bnext_20261106_fmonly_s42_to9000/9000'
def read(p):return json.loads(Path(p).read_text())
def put(p,v):
 p.parent.mkdir(exist_ok=True,parents=True);p.write_text(json.dumps(v,indent=2)+'\n')
def main():
 if (W/'MANIFEST.json').exists():return
 jobs=[];cpus=[]
 core=read(E/'validation/bn42_continue_20261106/eval_runtime/MANIFEST.json')['jobs']
 for j0 in core:
  if not j0['name'].startswith('bnext_20261106_9000_'):continue
  j=copy.deepcopy(j0);name=j['name'].replace('bnext_20261106_9000','pnext_20261107_9000');j.update(name=name,checkpoint=str(P9),case='P9000',service='pilot',interface='raw_prefix',out=str(W/'results/core'/name),batch_id='pnext_20261107_matched_small',machine='a100-2',gpu_count=1,port_base=43000+len(jobs)*50)
  descriptor=W/'descriptors'/(name+'.json');put(descriptor,j)
  jobs.append(dict(name=name,kind='core',priority=[0 if j['kind']=='e1' else 1 if j['kind']=='e0' else 2,len(jobs)],summary=str(Path(j['out'])/'summary.json'),descriptor=str(descriptor),command=[PY,'-B','-u',str(H/'launch_job.py'),'--job',str(descriptor),'--gpus','{gpu}','--sims-per-gpu','1']))
 plan=read(E/'validation/scaleup_20261104/EVAL_PLAN.json');held=E/'validation/unseen_e0_20261106'
 models={'P9000':dict(checkpoint=str(P9),service='scale',interface='raw_prefix',variant='check'),'bn9000':dict(checkpoint=str(B9),service='craft',variant='check')}
 for ti,t in enumerate(plan['cf_unseen_tasks8']):
  template=read(held/'descriptors'/f'unseen1106_P_{t}_r0.json')
  for mi,(model,m) in enumerate(models.items()):
   for rep in [0,1]:
    name=f'pnext1107_{model}_{t}_r{rep}';j=copy.deepcopy(template);j.update(m,name=name,case=model,replicate=rep,out=str(W/'results/held8'/name),port_base=44000+ti*600+mi*100+rep*30,batch_id='pnext_20261107_held8_same_frozen160',machine='a100-2')
    descriptor=W/'descriptors'/(name+'.json');put(descriptor,j)
    jobs.append(dict(name=name,kind='held8',model=model,task=t,replicate=rep,priority=[3,ti,rep,mi],summary=str(Path(j['out'])/'summary.json'),descriptor=str(descriptor),command=[PY,'-B','-u',str(E/'eval/unseen_e0_20261106/worker.py'),'e0','--job',str(descriptor),'--gpu','{gpu}']))
 for ti,t in enumerate(plan['variant_tasks6']):
  scene=E/'validation/variant6_20261106/scenes'/t
  cases=read(scene/'VARIANT_CASES.json');old=read(E/'eval/variant_expand_20261031/craft_manifest_r4.json')
  manifest={k:old[k] for k in ['execute','denoise_steps','horizon','replicate','excluded_tasks','expert_interpretation','primary_budget','success','goal_definition']};manifest.update(protocol='pnext_20261107_variant6',batch_id='pnext_20261107_variant6_same_frozen120',machine='a100-2',cases=cases['cases'],models=models,cases_per_model=40,source_worker_sha256=hashlib.sha256((E/'eval/variant_expand_20261031/craft_worker_r4.py').read_bytes()).hexdigest(),scene_manifest=str(scene/'MANIFEST.json'))
  descriptor=W/'descriptors'/('variant_'+t+'.json');put(descriptor,manifest)
  for mi,model in enumerate(models):
   name='pnext1107_variant_'+t+'_'+model;out=W/'results/variant6'/t/model
   jobs.append(dict(name=name,kind='variant',task=t,model=model,priority=[4,ti,mi],summary=str(out/'validation/craft_variant_r4_20261101'/model/'summary.json'),command=[PY,'-B','-u',str(E/'validation/scaleup_20261104/run_variant_job.py'),'--manifest',str(descriptor),'--output-root',str(out),'--phase','policy','--model',model,'--gpu','{gpu}','--port',str(51000+ti*500+mi*80)]))
 assert len(jobs)==50,len(jobs)
 put(W/'MANIFEST.json',dict(jobs=jobs,created_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),new_jobs=50,reused_B0_P4000_bn4000_results=True,models=models,wait_for_P9000=True,mainline_training_not_changed=True))
 print('Registered50: core6,held8 bothmodels32,variant6 bothmodels12')
if __name__=='__main__':main()
