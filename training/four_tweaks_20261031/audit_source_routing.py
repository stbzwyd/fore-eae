"""CPU source-routing audit using native MixtureDataset and TorchDataLoader.
Real segment indices and loader shuffle, labels-only payload (no image decode).
This is an exposure audit, not a model training or full decoded-batch smoke.
"""
import collections, hashlib, json, os, sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'training'))
import eae_config
eae_config.prepare_imports()
import numpy as np
from openpi.training.data_loader import MixtureDataset,TorchDataLoader
BASE=549787
CF=ROOT/'training/cf_demos/dev8_ep0_29_plus_motion_collection_v2_20261026T071319Z'
PRESS=ROOT/'training/cf_demos/dev8_ep0_29_plus_push_press_20261027_v1'
NAMES=['standard','original_cf','push_pair','press_pair']
class SourceLabels:
 def __init__(self,n,extra=False):self.n=n;self.extra=extra
 def __len__(self):return self.n
 def __getitem__(self,i):
  i=int(i)
  source=0 if not self.extra else 1 if i<73955 else 2 if i<82800 else 3
  return {'source':np.int32(source),'frame':np.int64(i)}
class ReturnStandard:
 """Candidate A: half press occurrences are deterministically remapped to base."""
 def __init__(self,mix):self.mix=mix
 def __len__(self):return len(self.mix)
 def __getitem__(self,i):
  i=int(i)
  if i>=BASE:
   j=(i-BASE)%83600
   # Keep all 800 frames across alternating repetitions; no trajectory half discarded.
   if j>=82800 and (i-BASE)//83600%2==1:return self.mix._base[(i-BASE)%BASE]
  return self.mix[i]
def counts(dataset,steps=5000):
 loader=TorchDataLoader(dataset,local_batch_size=64,shuffle=True,num_workers=0,seed=43,num_batches=steps,framework='pytorch')
 result=collections.Counter()
 for batch in loader:result.update(int(x) for x in batch['source'])
 return {name:{'count':result[i],'percent':result[i]*100/(64*steps)} for i,name in enumerate(NAMES)}
def exhaustive(ds):
 c=collections.Counter(int(ds[i]['source']) for i in range(len(ds)))
 return {n:{'count':c[i],'percent':c[i]*100/len(ds)} for i,n in enumerate(NAMES)}
def main():
 fm=MixtureDataset(SourceLabels(BASE),SourceLabels(82800,True),.25)
 pr=MixtureDataset(SourceLabels(BASE),SourceLabels(83600,True),.25)
 new=ReturnStandard(pr)
 segments=json.loads((PRESS/'segments.json').read_text())
 assert max(s['hi'] for s in segments)==83600
 assert all(s['hi']<=73955 or s['lo']>=73955 for s in segments)
 assert all(s['hi']<=82800 or s['lo']>=82800 for s in segments)
 out=dict(status='CPU_ROUTING_AUDIT',seed=43,batch=64,steps=5000,samples=320000,
  implementation='Native MixtureDataset and TorchDataLoader; actual returned labels from source-index proxy payloads; excludes image decode and caption OS RNG',
  native_source_sha256=hashlib.sha256((ROOT/'code/pi05/src/openpi/training/data_loader.py').read_bytes()).hexdigest(),
  old_data_sha256={str(p/'segments.json'):hashlib.sha256((p/'segments.json').read_bytes()).hexdigest() for p in [CF,PRESS]},
  rows={})
 for name,d in [('FM43',fm),('press43',pr),('candidate_return_standard',new)]:
  out['rows'][name]={'dataset_size':len(d),'returned_5000_steps':counts(d),'exhaustive_router':exhaustive(d)}
 out['conflict']='FM43 and press43 already have identical standard mass. Returning freed press mass to standard necessarily raises standard above FM43; keeping it equal requires redistributing to non-press CF instead.'
 path=ROOT/'validation/four_tweaks_20261031/SOURCE_ROUTING_AUDIT.json'
 with path.open('x') as f:json.dump(out,f,indent=2)
 print(json.dumps(out,indent=2))
if __name__=='__main__':main()
