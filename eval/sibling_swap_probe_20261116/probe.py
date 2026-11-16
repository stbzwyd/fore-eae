"""Same observation and noise, changed task language; matched noise floor."""
import argparse,datetime,json,sys,hashlib,time
from pathlib import Path
import numpy as np
H=Path(__file__).resolve().parent;E=H.parents[1];W=E/'validation/sibling_swap_probe_20261116'
def main(model):
 panel=json.loads((W/'PANEL.json').read_text());d=panel['models'][model];out=W/'results'/model;out.mkdir(parents=True,exist_ok=True)
 sys.path.insert(0,str(E/'training'));import eae_config
 sys.path.insert(0,str(E/'training/scaleup_20261104'));import serve_scale
 if d['interface']!='base':serve_scale.install(d['interface'])
 _,cfg=eae_config.build_config(variant='base' if d['interface']=='base' else 'check',exp_name='sibling_swap_probe')
 from openpi.policies import policy_config
 sys.path.insert(0,str(E/'eval'));from eae_serve import raw_observation
 policy=policy_config.create_trained_policy(cfg,Path(d['checkpoint']),sample_kwargs={'num_steps':10})
 done={};rowsfile=out/'rows.jsonl'
 if rowsfile.exists():
  for line in rowsfile.read_text().splitlines():
   r=json.loads(line);done[(r['task'],r['sibling'],r['episode'],r['frame'])]=r
 for pi,pair in enumerate(panel['pairs']):
  for task,sibling in [pair,pair[::-1]]:
   for scene in panel['scenes'][task]:
    ep=scene['episode'];root=W/'inputs'/task/f'episode{ep:03d}'
    if not (root/'READY.json').exists():continue
    meta=json.loads((root/'READY.json').read_text());z=np.load(root/'observations.npz');other=panel['scenes'][sibling][ep]['language']
    for i,frame in enumerate(z['frames']):
     key=(task,sibling,ep,int(frame))
     if key in done:continue
     noise=np.random.default_rng(np.random.SeedSequence([11162026,panel['tasks'].index(task),scene['seed'],ep,int(frame),0])).standard_normal((50,32)).astype(np.float32)
     noise2=np.random.default_rng(np.random.SeedSequence([11162026,panel['tasks'].index(task),scene['seed'],ep,int(frame),1])).standard_normal((50,32)).astype(np.float32)
     images=[z[c][i] for c in ['head','left','right']];state=z['state'][i]
     actions=[np.asarray(policy.infer(raw_observation(images,state,lang),noise=n)['actions'])[:25,:14] for lang,n in [(scene['language'],noise),(other,noise),(scene['language'],noise2)]]
     assert all(x.shape==(25,14) and np.isfinite(x).all() for x in actions)
     delta=float(np.linalg.norm(actions[0]-actions[1]));floor=float(np.linalg.norm(actions[0]-actions[2]));ratio=delta/floor if floor>1e-12 else None
     row=dict(model=model,task=task,sibling=sibling,episode=ep,seed=scene['seed'],frame=int(frame),fraction=panel['fractions'][i],language=scene['language'],swapped_language=other,command_l2=delta,noise_l2=floor,ratio=ratio,zero_noise_floor=floor<=1e-12,checkpoint=d['checkpoint'],source=str(root/'observations.npz'),noise_sha256=hashlib.sha256(noise.tobytes()).hexdigest(),control=pi==len(panel['pairs'])-1)
     with rowsfile.open('a') as f:f.write(json.dumps(row)+'\n')
     done[key]=row
     (out/'PROGRESS.json').write_text(json.dumps(dict(done=len(done),expected=900,utc=datetime.datetime.now(datetime.timezone.utc).isoformat())))
     np.savez_compressed(out/(f'{task}__{sibling}__{ep:03d}_{int(frame)}.npz'),original=actions[0],swapped=actions[1],new_noise=actions[2])
 (out/'RESULT.json').write_text(json.dumps(dict(complete=True,rows=len(done),requested=900,missing=900-len(done),checkpoint=d['checkpoint'],trained=False)))
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--model',required=True);main(p.parse_args().model)
