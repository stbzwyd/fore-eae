"""Register core8 old scenes, three fixed checkpoints, execute25 only."""
import hashlib,json
from pathlib import Path
H=Path(__file__).resolve().parent;E=H.parents[1];W=E/'validation/exec25_oldscene_20261111'
B=E.parent/'20261019_pi05_control_confirmation/evaluation/checkpoint030000_all50'
TASKS=('beat_block_hammer','blocks_ranking_size','click_alarmclock','click_bell','handover_block','move_can_pot','move_pillbottle_pad','move_stapler_pad')
def read(p):return json.loads(p.read_text())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def freeze(p,d):
 p.parent.mkdir(parents=True,exist_ok=True)
 if p.exists():assert read(p)==d,'Preserve frozen registration'
 else:p.write_text(json.dumps(d,indent=2)+'\n')
def main():
 c=read(B/'official_eval_contract.json'); jobs=[]
 models={'B0':(c['official_model_checkpoint'],'base',30000,30000),
 'expanded_plain':(str(E/'checkpoints/pi05_aloha_full_base/scaleup_20261104_plain_s42/9000'),'raw_prefix',9000,10000),
 'expanded_bn':(str(E/'checkpoints/pi05_aloha_full_base/scaleup_20261104_bottleneck_s42/9000'),'bottleneck',9000,10000)}
 for i,task in enumerate(TASKS):
  host='a100-'+str((i+2)%3+1);panel=c['panels'][task]
  assert sha(Path(panel['path']))==panel['sha256'] and [s['episode'] for s in panel['scenes']]==list(range(20))
  for order,(model,(checkpoint,interface,step,updates)) in enumerate(models.items()):
   cp=Path(checkpoint); assert (cp/'params/_METADATA').is_file() and (cp/'assets').is_dir()
   name='exec25_'+model+'__'+task;out=W/'results'/model/task;dpath=W/'descriptors'/(name+'.json')
   d=dict(name=name,model=model,interface=interface,task=task,checkpoint=str(cp),checkpoint_step=step,total_optimizer_updates=updates,out=str(out),
    historical_contract=str(B/'official_eval_contract.json'),historical_contract_sha256=sha(B/'official_eval_contract.json'),noise_contract=c['noise_contract'],
    execute_steps=25,denoise_steps=10,horizon=50,scene_panel=panel,coverage_group='EXEC25_OLDSCENE',coverage_panel='core8_oldscene',port_base=58100,
    purpose='Same historical core8 scenes; isolate execution25 versus execution50; B0/plain/bottleneck',assigned_host=host,source_marker='claude-exec25-oldscene-diag-20261111')
   freeze(dpath,d)
   jobs.append(dict(name=name,model=model,task=task,group='EXEC25_OLDSCENE',panel='core8_oldscene',checkpoint=str(cp),descriptor=str(dpath),summary=str(out/'summary.json'),assigned_host=host,
    requires_verified_return=False,priority=[-5,i,order],command=['/usr/bin/python3','-B',str(H/'launch_job.py'),'--job',str(dpath),'--gpu','{gpu}'],purpose=d['purpose']))
 manifest=dict(status='REGISTERED',source_marker='claude-exec25-oldscene-diag-20261111',jobs=jobs,
  counts=dict(registered=24,models=3,tasks=8,scenes_per_task=20,new_episodes=480),same_task_models_same_assigned_host=True,
  smoke_job='exec25_B0__beat_block_hammer',execute_steps=25,noise_contract=c['noise_contract'],fresh_test=False,
  change_only='execute_steps50_to25; checkpoints, original scenes, instruction, noise function, native step limit and action horizon retained')
 freeze(W/'MANIFEST.json',manifest);print(json.dumps({'registered':len(jobs),'counts':manifest['counts'],'assigned_hosts':{t:jobs[3*i]['assigned_host'] for i,t in enumerate(TASKS)}}))
if __name__=='__main__':main()
