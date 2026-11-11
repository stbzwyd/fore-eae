from pathlib import Path
import json,datetime,math,hashlib
import numpy as np
E=Path('/data/yandong.wang/workspace/fore/v2/runs/20261020_eae');D=E/'validation/live_results_20261111_0143';W=E/'validation/closed_loop_20261110';N='nocf_20261110_plain_s42'
def read(p):return json.loads(p.read_text())
def rows(root):
 out={}
 for p in root.glob('*/episode*/result.json'):
  x=read(p)
  if x.get('complete') is True and isinstance(x.get('success'),bool):
   k=(x['task'],x['episode'],x['seed'],x.get('replicate',0));assert k not in out;out[k]=x
 return out
def pair(a,b,allow_prompt=False):
 ks=sorted(set(a)&set(b));assert ks
 fields=['execute','arm','rate','candidates','select','step_limit','language']
 mismatch=[{'key':k,'field':f,'a':a[k].get(f),'b':b[k].get(f)} for k in ks for f in fields if a[k].get(f)!=b[k].get(f)]
 assert not mismatch,mismatch[:3]
 v=np.array([[int(a[k]['success']),int(b[k]['success'])] for k in ks]);draw=np.random.default_rng(0).integers(len(ks),size=(2000,len(ks)));boot=v[draw].mean(axis=1);ci=np.quantile(boot[:,1]-boot[:,0],[.025,.975]);win=int((v[:,1]>v[:,0]).sum());loss=int((v[:,1]<v[:,0]).sum());n=win+loss;pv=min(1,2*sum(math.comb(n,k) for k in range(min(win,loss)+1))/2**n) if n else 1
 tasks={t:{'n':sum(k[0]==t for k in ks),'a':sum(a[k]['success'] for k in ks if k[0]==t),'b':sum(b[k]['success'] for k in ks if k[0]==t)} for t in sorted({k[0] for k in ks})}
 return {'n':len(ks),'a_successes':int(v[:,0].sum()),'b_successes':int(v[:,1].sum()),'delta_pp':float((v[:,1].mean()-v[:,0].mean())*100),'ci95_pp':(ci*100).tolist(),'b_wins':win,'b_losses':loss,'sign_p':pv,'tasks':tasks,'keys_sha256':hashlib.sha256(json.dumps(ks).encode()).hexdigest(),'protocol_mismatches':mismatch}
def panel(roots):
 rs={m:rows(r) for m,r in roots.items()};data={}
 for m,r in roots.items():
  s=read(r/'summary.json');data[m]={'completed':s['complete'],'episodes':len(rs[m]),'expected':s['expected'],'successes':sum(x['success'] for x in rs[m].values()),'tasks':s.get('tasks'),'source':str(r),'summary_time_utc':datetime.datetime.fromtimestamp(s['time'],datetime.timezone.utc).isoformat()}
 return rs,data
models=['B0','P9000','bn9000','expanded_plain','expanded_bn',N];hroots={m:W/'results'/m/f'closed1110_{m}__held160_r0' for m in models};hr,hdata=panel(hroots)
croots={'B0':W/'results/B0/closed1110_B0__core160_r0',N:W/'results'/N/f'closed1110_{N}__core160_r0','P9000':E/'validation/p_continue_20261107/results/core/pnext_20261107_9000_e1_r0','bn9000':E/'validation/bn42_continue_20261106/eval_runtime/results/bnext_20261106_9000_e1_r0','expanded_plain':E/'validation/p_continue_20261107/results/expanded_plain_core/expandedplain_20261109_core_e1_r0','expanded_bn':E/'validation/p_continue_20261107/results/expanded_core/expandedbn_20261108_core_e1_r0'}
cr,cdata=panel(croots)
hpairs={f'{a} -> {b}':pair(hr[a],hr[b]) for a,b in [('B0','P9000'),('B0','bn9000'),('B0','expanded_plain'),('B0','expanded_bn'),('B0',N),('P9000','bn9000'),('expanded_plain','expanded_bn'),(N,'P9000'),(N,'expanded_plain')]}
cpairs={f'{a} -> {b}':pair(cr[a],cr[b]) for a,b in [('B0',N),('B0','P9000'),('B0','bn9000'),('P9000','bn9000'),('expanded_plain','expanded_bn'),('P9000',N),('expanded_plain',N),(N,'bn9000'),(N,'expanded_bn')]}
broots={c:W/'results'/N/f'closed1110_{N}__blank80_{c}_r0' for c in ['original','empty']};br,bdata=panel(broots);blank=pair(br['original'],br['empty'],True)
hardroots={t:W/'results'/N/f'closed1110_{N}__hard3_{t}_r0' for t in ['beat_block_hammer','blocks_ranking_size','move_can_pot']};hard,harddata=panel(hardroots)
e0=[]
for j in read(W/'MANIFEST.json')['jobs']:
 if j['model']==N and j['panel']=='held8_r0':
  root=Path(j['summary']).parent;s=read(Path(j['summary'])) if Path(j['summary']).exists() else {};done=sum(read(p).get('complete') is True for p in root.glob('*/episode*/result.json'));e0.append({'name':j['name'],'summary_complete':s.get('complete',False),'completed_episodes':done,'expected':20,'source':str(root)})
r={'utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),'machine':'a100-2','statistical_method':{'bootstrap':'paired scene bootstrap, matching task/episode/seed/replicate, fixed task panel','samples':2000,'numpy_rng_seed':0,'ci':'percentile 95%, same method as eval/e0_v11.py paired_stats','training_seed':42,'scope':'within this fixed evaluation panel; not a training-seed CI'},'protocol_note':'All result rows matched task/episode/seed/replicate and execute/arm/rate/candidates/select/step_limit/language. B0 native selector uses variant=base; trained models use variant=check but fixed action, no candidates, no selector, no abort. This is loader compatibility, not guidance. All comparison result paths retain execution batches.','held160':{'models':hdata,'comparisons':hpairs,'common_all_six':len(set.intersection(*(set(x) for x in hr.values())))},'core160':{'models':cdata,'comparisons':cpairs,'common_all_six':len(set.intersection(*(set(x) for x in cr.values())))},'R1_plain_blank80':{'models':bdata,'empty_minus_original':blank},'R1_plain_hard3':{'tasks':harddata,'successes':sum(x['successes'] for x in harddata.values()),'episodes':sum(x['episodes'] for x in harddata.values())},'R1_plain_held8_e0_partial':e0}
(D/'CLOSURE_REPORT.json').write_text(json.dumps(r,ensure_ascii=False,indent=2)+'\n')
print('HELD',json.dumps(hpairs,ensure_ascii=False));print('CORE',json.dumps(cpairs,ensure_ascii=False));print('BLANK',json.dumps(blank,ensure_ascii=False));print('E0',json.dumps(e0))
