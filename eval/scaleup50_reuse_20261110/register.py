"""Two completed expanded checkpoints, 50 tasks each, paired host assignment."""
import hashlib,json
from pathlib import Path
H=Path(__file__).resolve().parent;E=H.parents[1];W=E/'validation/scaleup50_reuse_20261110';B=E.parent/'20261019_pi05_control_confirmation/evaluation/checkpoint030000_all50'
def read(p):return json.loads(p.read_text())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def freeze(p,d):
 p.parent.mkdir(parents=True,exist_ok=True)
 if p.exists():assert read(p)==d,'Preserve frozen registration'
 else:p.write_text(json.dumps(d,indent=2)+'\n')
def main():
 c=read(B/'official_eval_contract.json');summary=read(B/'summary.json');assert summary['complete'] and summary['episodes']==1000 and summary['successes']==709
 baseline=dict(source=str(B/'summary.json'),sha256=sha(B/'summary.json'),checkpoint=c['official_model_checkpoint'],successes=709,episodes=1000,
  rows=summary['rows'],execute_steps=50,denoise_steps=10,source_label='Historical B0; original files retained, not a new execution batch',
  machine_label='Historical deployment; old per-episode records do not record hostname',fresh_test=False)
 freeze(W/'BASELINE_REUSE.json',baseline)
 models={'expanded_plain':('scaleup_20261104_plain_s42','raw_prefix'),'expanded_bn':('scaleup_20261104_bottleneck_s42','bottleneck')};jobs=[]
 for i,task in enumerate(c['terminal_tasks']):
  host='a100-'+str(i%3+1);panel=c['panels'][task];assert sha(Path(panel['path']))==panel['sha256']
  for order,(model,(run,interface)) in enumerate(models.items()):
   cp=E/'checkpoints/pi05_aloha_full_base'/run/'9000';assert (cp/'params/_METADATA').is_file() and (cp/'assets').is_dir()
   name='hist50_'+model+'__'+task;out=W/'results'/model/task;dpath=W/'descriptors'/(name+'.json')
   d=dict(name=name,model=model,interface=interface,task=task,checkpoint=str(cp),out=str(out),historical_contract=str(B/'official_eval_contract.json'),historical_contract_sha256=sha(B/'official_eval_contract.json'),
    noise_contract=c['noise_contract'],execute_steps=50,denoise_steps=10,horizon=50,scene_panel=panel,coverage_group='HISTORICAL50',coverage_panel='historical50',port_base=57100,
    purpose='Expanded plain versus bottleneck across all50 tasks, exact historical B0 scene/text/noise/execute50 protocol',assigned_host=host)
   freeze(dpath,d)
   jobs.append(dict(name=name,model=model,task=task,group='HISTORICAL50',panel='historical50',checkpoint=str(cp),descriptor=str(dpath),summary=str(out/'summary.json'),
    assigned_host=host,requires_verified_return=False,priority=[8.5,i,order],command=['/usr/bin/python3','-B',str(H/'launch_job.py'),'--job',str(dpath),'--gpu','{gpu}'],purpose=d['purpose']))
 freeze(W/'MANIFEST.json',dict(status='REGISTERED',jobs=jobs,counts={'registered':100,'models':2,'tasks':50,'scenes_per_task':20,'new_episodes':2000,'historical_baseline_reused':1000},
  baseline=str(W/'BASELINE_REUSE.json'),same_task_models_same_assigned_host=True,execute_steps=50,noise_contract=c['noise_contract'],fresh_test=False,policy='After mainline, R1, held160, s43 and IOQ; before selectivity; no preemption'))
 print(json.dumps({'registered':len(jobs),'historical_baseline':709,'baseline_denominator':1000}))
if __name__=='__main__':main()
