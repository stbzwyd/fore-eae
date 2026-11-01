"""Thin worker: unchanged E0/noise, but missing experts must never regenerate."""
import hashlib,json,sys
from pathlib import Path
HERE=Path(__file__).resolve().parent;EVAL=HERE.parent;sys.path.insert(0,str(EVAL))
from e0_fixed_panel_contract_20261031 import validate_copied
class NoPlanningFallback:
 def __index__(self):raise RuntimeError('FIXED_EXPERT_REQUIRED: cache disappeared; independent expert generation is forbidden')
def main():
 spec_path=Path(sys.argv[sys.argv.index('--spec')+1]);spec=json.loads(spec_path.read_text());out=Path(spec['out']);binding=json.loads((out/'EXPERT_PANEL_BINDING.json').read_text())
 if str(Path(spec['expert_source']).resolve())!=str(Path(binding['root']).resolve()):raise ValueError('Worker expert source does not match frozen binding')
 rows=validate_copied(binding,out,spec['tasks'],spec['episodes']);shard=int(sys.argv[sys.argv.index('--shard')+1]);proof=dict(expert_panel=binding,scenes=len(rows),strict_no_regeneration=True,worker_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),replicate=spec.get('replicate',0))
 proofpath=out/f'FIXED_EXPERT_WORKER_shard{shard}.json'
 if proofpath.exists():
  if json.loads(proofpath.read_text())!=proof:raise ValueError('Fixed expert worker proof changed')
 else:
  with proofpath.open('x') as f:json.dump(proof,f,indent=2)
 import step_eval as legacy
 legacy.EXPERT_ATTEMPTS=NoPlanningFallback()
 if spec.get('replicate',0)==1:
  import step_eval_noise_rep_20261028 as repeat
  return repeat.main()
 if spec.get('replicate',0)!=0:raise ValueError('Only registered rep0/rep1')
 return legacy.main()
if __name__=='__main__':main()
