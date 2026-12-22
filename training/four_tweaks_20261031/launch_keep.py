"""New C launcher; all inherited E4 fields fixed, no GPU in plan mode."""
import argparse,hashlib,json,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT/'training/loss_variants'))
import launch_swapped_preference_20261027 as old
NAME='explore_e4_w01_keepfm_s42'
TEACHER=ROOT/'checkpoints/pi05_aloha_full_base/motiona100_20261027_v2_push_s42/5000/params'
def main(argv=None):
 p=argparse.ArgumentParser();p.add_argument('--mode',choices=['plan','inspect','train'],default='plan');p.add_argument('--smoke-steps',type=int,choices=[0,50],default=0);a=p.parse_args(argv)
 if not TEACHER.is_dir():raise FileNotFoundError(TEACHER)
 receipt=old.shared.receipt
 def enriched(args):
  out=receipt(args);out.update(four_tweak_protocol='e4_w01_keepFM42_20261031_v1',
   complete_objective='Unchanged E4 .1 main FM + preference + winner SFT, plus 1.0 * original-task conditional 14D keep MSE against frozen FM42',
   keep_weight=1.,keep_teacher=str(TEACHER),keep_dimensions=14,
   keep_mask='ck_labels[...,0]==0 (original standard task prompt)',keep_reduction='conditional mean over eligible samples; horizon and 14D mean',
   keep_same_main_noise_time_and_preprocessing=True,keep_scale_hard_stop='raw keep/fm >100 or nonfinite',
   C_new_parameterization=False,teacher_gradient=False,additional_teacher_and_student_forwards=2)
  for f in [Path(__file__),HERE/'keep_fm_runtime.py']:out['source_sha256'][str(f.relative_to(ROOT))]=hashlib.sha256(f.read_bytes()).hexdigest()
  return out
 old.shared.receipt=enriched
 writer=old.shared.legacy.write_actual_launch
 def write(config,launch):
  trace=writer(config,launch)
  import swapped_preference_runtime_20261027 as frozen
  from keep_fm_runtime import install
  frozen.install=lambda module,**kw:install(module,teacher_path=TEACHER,**kw)
  return trace
 old.shared.legacy.write_actual_launch=write
 args=['--mode',a.mode,'--exp-name',NAME,'--data-location','a100','--seed','42','--steps','5000','--fsdp-devices','8','--preference-weight','.1','--winner-sft-weight','.1']
 if a.smoke_steps:args+=['--smoke-steps','50']
 return old.main(args)
if __name__=='__main__':main()
