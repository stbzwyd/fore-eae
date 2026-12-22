"""Approved E4 retry: only preference weight .1 -> .02; fresh B0 and old data unchanged."""
import argparse,contextlib,hashlib,importlib.util,io,json,os,re,sys
from pathlib import Path
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[1]
NAME='explore_e4_swappref_w002_s42_20261029'
OLD_TRACE=ROOT/'validation/loss_common_input_20261026/runs/explore_e4_swappref_s42/LAUNCH.json'
OLD_NATIVE=ROOT/'launch_receipts/20261027T162800_762920Z_explore_e4_swappref_s42_train.json'
SOURCE=ROOT/'training/loss_variants/launch_swapped_preference_20261027.py'
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def main(argv=None):
 p=argparse.ArgumentParser();p.add_argument('--mode',choices=('plan','train'),default='plan');p.add_argument('--exp-name',default=NAME);p.add_argument('--smoke-steps',type=int,choices=(0,50),default=0);a=p.parse_args(argv)
 if not re.fullmatch(re.escape(NAME)+r'(?:_smoke50)?(?:_retry[123])?',a.exp_name):p.error('Use this fresh authorized experiment name')
 old=json.loads(OLD_TRACE.read_text());native=json.loads(OLD_NATIVE.read_text())
 assert old['preference_weight']==.1 and old['beta']==1. and old['winner_sft_weight']==.1
 assert old['seed']==42 and old['steps']==5000 and old['main_batch_size']==64 and old['pair_batch_size']==8 and old['cf_fraction']==.25
 assert native['freeze_filter']=='Nothing()' and native['ema_decay']==.99 and native['fsdp_devices']==8
 for relative,digest in old['source_sha256'].items():
  if sha(ROOT/relative)!=digest:raise ValueError('Frozen old E4 source changed: '+relative)
 for key in list(os.environ):
  if key.startswith('EAE_CF_'):os.environ.pop(key)
 sys.path.insert(0,str(SOURCE.parent));spec=importlib.util.spec_from_file_location('round2_frozen_e4',SOURCE);module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
 args=['--mode',a.mode,'--data-location','a100','--exp-name',a.exp_name,'--preference-weight','.02','--beta','1.0','--winner-sft-weight','.1',
       '--steps','5000','--seed','42','--fsdp-devices','8','--pair-pack',old['pair_pack'],'--pair-batch-size','8','--cf-demos',old['cf_demos'],'--init-params',old['initialization']]
 if a.smoke_steps:args+=['--smoke-steps','50']
 provenance=dict(round='exploration_round2_20261029',only_method_change='preference_weight 0.1 -> 0.02',old_result_preserved=True,
       old_e4_trace=str(OLD_TRACE),old_e4_trace_sha256=sha(OLD_TRACE),old_native_receipt_sha256=sha(OLD_NATIVE),fresh_B0=True,
       new_launcher_sha256=sha(__file__),winner_sft_weight_unchanged=.1,beta_unchanged=1.,reference_unchanged=True)
 if a.mode=='plan':
  stream=io.StringIO()
  with contextlib.redirect_stdout(stream):module.main(args)
  result=json.loads(stream.getvalue());result.update(provenance);result['mode']='plan';result['frozen_argv']=args
  print(json.dumps(result,indent=2));return 0
 original=module.shared.legacy.write_actual_launch
 def recorded(config,receipt):return original(config,dict(receipt,**provenance))
 module.shared.legacy.write_actual_launch=recorded
 try:return module.main(args)
 finally:module.shared.legacy.write_actual_launch=original
if __name__=='__main__':main()
