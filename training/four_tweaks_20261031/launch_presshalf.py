"""Prepare both explicit D interpretations; allocation must be selected upstream."""
import argparse,datetime as dt,importlib.util,json,os,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
NAME='motiona100_20261031_v2_push_presshalf_s43'
def main(argv=None):
 p=argparse.ArgumentParser();p.add_argument('--mode',choices=['plan','train'],default='plan');p.add_argument('--allocation',choices=['standard_fixed','return_standard'],required=True);p.add_argument('--smoke-steps',type=int,choices=[0,50],default=0);a=p.parse_args(argv)
 path=ROOT/'training/exploration_round2_20261029/press43_launch.py'
 spec=importlib.util.spec_from_file_location('preserved_press43_recipe',path);module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
 module.data_check();plan=module.plan(NAME,a.smoke_steps)
 plan.update(allocation=a.allocation,permitted_changes=['experiment name','press source exposure halved; explicitly selected remainder routing'],
             recipe_matches_press43=True,training_authorization='Requires parent-selected allocation after resolving conflicting standard-share instructions',
             no_source_data_edit=True)
 if a.mode=='plan':print(json.dumps(plan,indent=2));return
 if a.allocation!='standard_fixed':raise ValueError('User confirmed fixed75; return_standard is audit/plan only, never train')
 sys.path.insert(0,str(ROOT/'training'))
 import eae_config
 if a.smoke_steps:
  audit=ROOT/'validation/four_tweaks_20261031/decoded_smoke_sources'/dt.datetime.now(dt.timezone.utc).strftime('%Y%m%dT%H%M%SZ')
  os.environ['EAE_SMOKE_AUDIT_DIR']=str(audit)
  from press_source_observer import install
  install(a.allocation)
 old=eae_config.import_script
 def load(name):
  result=old(name)
  if name=='train':
   native_main=result.main
   def run(config):
    trace=ROOT/'validation/four_tweaks_20261031/runs'/config.exp_name
    trace.mkdir(parents=True,exist_ok=True)
    with (trace/'LAUNCH.json').open('x') as f:json.dump(dict(plan,actual_exp_name=config.exp_name,actual_checkpoint_dir=str(config.checkpoint_dir)),f,indent=2)
    from press_half_runtime import install
    install(result._data_loader,a.allocation,trace)
    return native_main(config)
   result.main=run
  return result
 eae_config.import_script=load
 module.NAME=NAME
 sys.argv=[str(path),'--mode','train','--exp-name',NAME]+(['--smoke-steps','50'] if a.smoke_steps else [])
 return module.main()
if __name__=='__main__':main()
