from pathlib import Path
import os,json,traceback
S=Path('/data/yandong.wang/workspace/fore/h20_shared_20261104');W=S/'validation/scaleup_recovery_20261108';root=S/'training/h20_public_base_20261026/lerobot/fore/robotwin2_clean50x50_official_pi05'
os.environ.update(HF_DATASETS_CACHE=str(S/'training/h20_public_base_20261026/hf_datasets_cache'),HF_LEROBOT_HOME=str(root.parents[1]))
import numpy as np
from datasets import load_dataset
meta=[json.loads(l) for l in (root/'meta/episodes.jsonl').read_text().splitlines()];info=json.loads((root/'meta/info.json').read_text());fps=info['fps'];expected=np.cumsum([m['length'] for m in meta])
rows={}
for mode in ['data_dir','explicit_episode_order']:
 if mode=='data_dir':ds=load_dataset('parquet',data_dir=str(root/'data'),split='train')
 else:
  files=[str(root/info['data_path'].format(episode_chunk=int(m['episode_index'])//info['chunks_size'],episode_index=int(m['episode_index']))) for m in sorted(meta,key=lambda m:m['episode_index'])]
  ds=load_dataset('parquet',data_files=files,split='train')
 ds=ds.with_format('numpy',columns=['timestamp','episode_index','index']);ep=np.asarray(ds['episode_index']);ts=np.asarray(ds['timestamp']);idx=np.asarray(ds['index']);diff=np.diff(ts);mask=np.ones(len(diff),bool);mask[expected[:-1]-1]=False;bad=np.flatnonzero((np.abs(diff-1/fps)>1e-3)&mask)
 rows[mode]=dict(frames=len(ep),metadata_frames=int(expected[-1]),metadata_boundary_bad=len(bad),index_nonsequential=int(np.sum(np.diff(idx)!=1)),episode_decreases=int(np.sum(np.diff(ep)<0)),first_bad=[dict(row=int(i),episode0=int(ep[i]),episode1=int(ep[i+1])) for i in bad[:6]])
 (W/'DATASET_ORDER_PROBE.json').write_text(json.dumps(rows,indent=2)+'\n');print(mode,rows[mode],flush=True)
