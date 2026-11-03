"""Lightweight CPU configuration check; no model init, data loader, or GPU."""
import dataclasses,json,os
from pathlib import Path
os.environ['CUDA_VISIBLE_DEVICES']='';os.environ['JAX_PLATFORMS']='cpu'
import launch
n=launch.build_launcher();c=n.configure('control');a=n.configure('aux03')
assert c.num_train_steps==4000 and a.num_train_steps==9000
assert c.lr_schedule==a.lr_schedule and c.lr_schedule.decay_steps==9000
assert c.batch_size==a.batch_size==64 and c.seed==a.seed==42
assert c.ema_decay==a.ema_decay==.99 and c.save_interval==a.save_interval==4000
assert c.weight_loader==a.weight_loader
assert c.model.craft_fm_only and not a.model.craft_fm_only
assert a.model.craft_beta==.009 and a.model.craft_gamma==.3
assert a.model.craft_aux_samples==c.model.craft_aux_samples==16
for key in dataclasses.asdict(c.model):
 if key not in ['craft_fm_only','craft_beta','craft_gamma']:
  assert getattr(c.model,key)==getattr(a.model,key),key
r=dict(status='PASS',checks=['control4000 early stop with original9000 LR schedule','aux03 approved scalar weights','same S1 init, architecture, batch64, seed42, EMA and save interval'],
 configurations={s:dict(exp_name=x.exp_name,steps=x.num_train_steps,model=repr(x.model),schedule=repr(x.lr_schedule),init=repr(x.weight_loader),batch=x.batch_size,seed=x.seed,save_interval=x.save_interval) for s,x in [('control',c),('aux03',a)]})
p=Path(__file__).resolve().parent/'CONFIG_ACCEPTANCE.json';p.write_text(json.dumps(r,indent=2)+'\n');print(json.dumps(r))
