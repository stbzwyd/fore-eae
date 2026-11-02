"""Read only trusted self-exported batches without initializing JAX or models."""
from pathlib import Path
import pickle,json,numpy as np
D=Path(__file__).resolve().parent
class Observation: pass
class Reader(pickle.Unpickler):
 def find_class(self,module,name):
  if module=='craft_model_20261031' and name=='CraftObservation':return Observation
  return super().find_class(module,name)
rows=[]
for i in range(2):
 with (D/'batches'/f'batch_{i}.pkl').open('rb') as f:o,a=Reader(f).load()
 valid=o.craft_valid
 rows.append(dict(batch=i,craft_valid=float(np.mean(valid)),craft_ref_exact=float(np.mean(o.craft_ref_match==1)),
  craft_ref_arm_verb=float(np.mean(o.craft_ref_match==2)),
  neg_motion=float(np.mean(o.craft_neg_valid[:,0]*valid)),neg_arm=float(np.mean(o.craft_neg_valid[:,1]*valid)),
  neg_object=float(np.mean(o.craft_neg_valid[:,2]*valid)),actions_shape=list(a.shape),
  anchor_remaining=np.sum(o.craft_anchor_tmask,axis=-1).tolist()))
expected=[dict(craft_valid=.375,craft_ref_exact=.125,craft_ref_arm_verb=0.,neg_motion=.25,neg_arm=.375,neg_object=.125),dict(craft_valid=.375,craft_ref_exact=.25,craft_ref_arm_verb=.125,neg_motion=.375,neg_arm=.375,neg_object=.25)]
match=all(all(r[k]==v for k,v in want.items()) for r,want in zip(rows,expected))
result=dict(status='MATCH_OLD_LOG_AGGREGATES' if match else 'MISMATCH_OLD_LOG_AGGREGATES',rows=rows,expected=expected,
 limitation='Matching six recorded aggregates per batch strengthens reconstruction provenance, but old full batch bytes were not saved.')
(D/'BATCH_SIGNATURES.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result))
