"""SIM worker: per-scene counterfactual feasibility on the exact new E0 paths."""
import argparse,json,sys
from pathlib import Path
HERE=Path(__file__).resolve().parent;E=HERE.parents[1];sys.path[:0]=[str(E/'eval'),str(E/'eval/craft_h20_20261101')]

def main():
 p=argparse.ArgumentParser();p.add_argument('--scene-root',type=Path,required=True);p.add_argument('--output',type=Path,required=True);p.add_argument('--task',required=True);a=p.parse_args();root=a.scene_root.resolve();out=a.output.resolve()
 import cf_expert
 from e0_fixed_panel_contract_20261031 import copy_strict
 from prepare_eval import sha
 binding=dict(root=str(root/'expert'),manifest=str(root/'expert/MANIFEST.json'),manifest_sha256=sha(root/'expert/MANIFEST.json'))
 # No new planning of factual starts, no replacement seeds, no success filtering.
 copy_strict(binding,out,[a.task],list(range(20)))
 args=argparse.Namespace(name='scaleup1104_cf_feasibility_'+a.task,out=out,tasks=[a.task],episodes=list(range(20)),panel=root/'panels',stride=1,num_shards=1,shard=0)
 original_atomic=cf_expert.eae_run.atomic
 def scoped_atomic(path,value):
  path=Path(path)
  if path==out/'worker0.json':path=out/('worker_'+a.task+'.json')
  return original_atomic(path,value)
 cf_expert.eae_run.atomic=scoped_atomic
 cf_expert.worker(args)
 # Existing worker preserves unsupported/precondition/plan_failed/error rows.
 report=cf_expert.summarize(out)
 with (out/('COVERAGE_'+a.task+'.json')).open('w')as f:json.dump(dict(report,source_expert_manifest=binding,for_evaluation_only=True,motion_expert_support='Existing cf_expert covers arm/object only; no fabricated motion feasibility labels'),f,indent=2)
if __name__=='__main__':main()
