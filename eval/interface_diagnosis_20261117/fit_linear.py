"""CPU linear decoders with scene-held-out outer folds; no model updates."""
from diag_common import *
import numpy as np
ALPHAS=[.01,.1,1.,10.,100.,1000.]

def predict(X,y,groups,classification=False,shuffle=False):
 y=np.asarray(y);prediction=np.zeros_like(y,dtype=float);prior=np.zeros_like(y,dtype=float);chosen=[]
 for f in range(5):
  test=groups%5==f;val=groups%5==(f+1)%5;train=~(test|val)
  if not all(np.any(a) for a in [train,val,test]):raise ValueError('Missing scene split')
  mu=X[train].mean(0);sd=X[train].std(0);sd=np.where(sd>1e-5,sd,1)
  a=(X[train]-mu)/sd;b=(X[val]-mu)/sd;c=(X[test]-mu)/sd
  yt=y[train].copy()
  if shuffle:
   # Same shuffled whole-scene correspondence for all three frames.
   scenes=np.unique(groups[train]); perm=np.random.default_rng(1711+f).permutation(scenes)
   source={int(i):int(j) for i,j in zip(scenes,perm)};tr=np.where(train)[0]
   for i in scenes:
    dst=np.where(groups[tr]==i)[0];src=np.where(groups[tr]==source[int(i)])[0];yt[dst]=y[tr[src]]
  ym=yt.mean(0);K=a@a.T/a.shape[1];best=None
  for alpha in ALPHAS:
   weights=np.linalg.solve(K+alpha*np.eye(len(K)),yt-ym)
   pv=(b@a.T/a.shape[1])@weights+ym
   loss=float(np.mean((pv-y[val])**2))
   if best is None or loss<best[0]:best=(loss,alpha,weights)
  prediction[test]=(c@a.T/a.shape[1])@best[2]+ym;prior[test]=ym;chosen.append(best[1])
 return prediction,prior,chosen

def bootstrap(values):
 vals=np.asarray(values);rng=np.random.default_rng(1711);bs=np.mean(rng.choice(vals,(2000,len(vals)),replace=True),axis=1)
 return np.quantile(bs,[.025,.975]).tolist()

def main():
 rows=[];details=[];missing=[]
 for task in TASKS:
  labels=[];groups=[];fractions=[];features={}
  for ep in range(30):
   root=W/'inputs'/task/f'episode{ep:03d}';pa=W/'features/expanded_plain'/f'{task}__{ep:03d}.npz';pb=W/'features/expanded_bn'/f'{task}__{ep:03d}.npz'
   if not all(p.exists() for p in [root/'LABELS.json',pa,pb]):missing.append(f'{task}/{ep}');continue
   lab=read(root/'LABELS.json')['labels'];labels+=lab;groups.extend([ep]*3);fractions.extend([0,.25,.5])
   with np.load(root/'observations.npz') as obs:features.setdefault('proprio_fraction_baseline',[]).append(np.concatenate([obs['state'],np.asarray([0,.25,.5])[:,None]],axis=1))
   for p in [pa,pb]:
    with np.load(p) as z:
     for k in z.files:features.setdefault(k,[]).append(z[k])
  if len(labels)<45:continue
  groups=np.asarray(groups);Y=np.asarray([l['xyz'] for l in labels]);N,O,_=Y.shape;position_errors={}
  for name,parts in features.items():
   X=np.concatenate(parts).astype(np.float64)
   pred,prior,alpha=predict(X,Y.reshape(N,-1),groups);pred=pred.reshape(Y.shape);prior=prior.reshape(Y.shape)
   err=np.linalg.norm(pred-Y,axis=-1)*100;err0=np.linalg.norm(prior-Y,axis=-1)*100;position_errors[name]=err
   shuffled,_,_=predict(X,Y.reshape(N,-1),groups,shuffle=True);es=np.linalg.norm(shuffled.reshape(Y.shape)-Y,axis=-1)*100
   rows.append(dict(task=task,representation=name,observations=N,scenes=len(set(groups.tolist())),position_mean_euclidean_cm=err.mean(0).tolist(),position_rmse_cm=(100*np.sqrt(np.mean((pred-Y)**2,axis=(0,2)))).tolist(),mean_baseline_error_cm=err0.mean(0).tolist(),shuffle_error_cm=es.mean(0).tolist(),alpha_per_fold=alpha))
   details.append(dict(task=task,representation=name,groups=groups.tolist(),fractions=fractions,error_cm=err.tolist()))
   for frac in [0,.25,.5]:
    mask=np.asarray(fractions)==frac
    rows.append(dict(task=task,representation=name,fraction=frac,position_mean_euclidean_cm=err[mask].mean(0).tolist(),mean_baseline_error_cm=err0[mask].mean(0).tolist(),shuffle_error_cm=es[mask].mean(0).tolist()))
   # Identity of spatial slots: fixed actor-ID targets would be trivial.
   order=np.argsort(Y[:,:,0],axis=1);ids=np.asarray([l['identity'] for l in labels]);spatial=np.take_along_axis(ids,order,axis=1)
   for slot in range(O):
    classes=np.unique(spatial[:,slot]);truth=spatial[:,slot]
    if len(classes)<2:
     rows.append(dict(task=task,representation=name,slot=slot,identity_status='CONSTANT_NOT_SCORED'));continue
    target=(truth[:,None]==classes[None,:]).astype(float)
    logits,base,_=predict(X,target,groups,classification=True);pr=classes[logits.argmax(1)];pr0=classes[base.argmax(1)]
    rows.append(dict(task=task,representation=name,spatial_slot=slot,identity_status='MEASURED',classes=classes.tolist(),accuracy=float(np.mean(pr==truth)),majority_accuracy=float(np.mean(pr0==truth)),balanced_accuracy=float(np.mean([np.mean(pr[truth==c]==c) for c in classes])),label_warning='Some identities may be specified in instruction; does not isolate visual recognition'))
  for dim in [1024,4096]:
   plain=position_errors[f'plain_prefix_d{dim}']
   for rep in ['bn_state32','bn_skill32','bn_all64']:
    difference=position_errors[f'{rep}_d{dim}']-plain
    scene_diff=np.stack([difference[groups==g].mean(0) for g in sorted(set(groups.tolist()))])
    item=dict(task=task,comparison=f'{rep}-plain_prefix',dim=dim,error_difference_cm=scene_diff.mean(0).tolist(),ci95_per_object=[bootstrap(scene_diff[:,o]) for o in range(O)])
    if O==3:
     interaction=scene_diff[:,1:].mean(1)-scene_diff[:,0];item.update(later_objects_minus_first_error_gap_cm=float(interaction.mean()),interaction_ci95=bootstrap(interaction))
    rows.append(item)
 atomic(W/'LINEAR_REPORT.json',dict(utc=now(),complete=not missing,missing=missing,rows=rows,interpretation='linear accessibility only, last layer and fixed projections; not causal proof of absence',model_trained=False))
 atomic(W/'LINEAR_PREDICTION_ERRORS.json',dict(rows=details))
 print('Wrote LINEAR_REPORT.json',len(rows),'missing',len(missing))
if __name__=='__main__':main()
