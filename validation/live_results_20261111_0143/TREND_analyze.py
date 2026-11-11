from pathlib import Path
import json,datetime,hashlib,math,itertools
import numpy as np
E=Path('/data/yandong.wang/workspace/fore/v2/runs/20261020_eae');D=E/'validation/live_results_20261111_0143';old=json.loads((D/'CLOSURE_REPORT.json').read_text());R=E/'validation/coverage_20261109/results';B=2000;SEED=0
def rows(root):
 r={}
 for p in Path(root).glob('*/episode*/result.json'):
  x=json.loads(p.read_text())
  if x.get('complete') and isinstance(x.get('success'),bool):r[(x['task'],x['episode'],x['seed'],x.get('replicate',0))]=x
 return r
def croot(model):return old['core160']['models'][model]['source']
def qroot(name):return str(R/name/(name+'__core160_r0'))
groups=[('4_tasks_s42',4,42,qroot('curve4_20261109_plain_s42'),qroot('curve4_20261109_bn_s42')),('8_tasks_s42',8,42,croot('P9000'),croot('bn9000')),('8_tasks_s43',8,43,qroot('small8_20261109_plain_s43'),qroot('small8_20261109_bn_s43')),('16_tasks_s42',16,42,croot('expanded_plain'),croot('expanded_bn')),('35_tasks_s42',35,42,qroot('curveall_20261109_plain_s42'),qroot('curveall_20261109_bn_s42'))]
allrows={};sources={}
for name,x,seed,a,b in groups:
 allrows[name]=(rows(a),rows(b));sources[name]={'plain':a,'bottleneck':b,'seed':seed,'nominal_pack_tasks':x}
keys=sorted(set.intersection(*(set(z) for a in allrows.values() for z in a)));assert len(keys)==160
for a in allrows.values():
 for m in a:assert len(m)==160
reference=allrows[groups[0][0]][0]
for pair in allrows.values():
 for r in pair:
  for k in keys:
   for f in ['execute','arm','rate','candidates','select','step_limit','language']:
    assert r[k].get(f)==reference[k].get(f),(k,f)
V=np.array([[[int(allrows[name][j][k]['success']) for j in [0,1]] for name,*_ in groups] for k in keys]);delta=V[:,:,1]-V[:,:,0];draw=np.random.default_rng(SEED).integers(len(keys),size=(B,len(keys)));ci=lambda a:(100*np.quantile(a,[.025,.975])).tolist()
def sign(w,l):
 n=w+l;return min(1.,2*sum(math.comb(n,k) for k in range(min(w,l)+1))/2**n) if n else 1.
per={}
for i,(name,x,seed,a,b) in enumerate(groups):
 v=V[:,i];w=int((delta[:,i]>0).sum());l=int((delta[:,i]<0).sum());per[name]={'n':len(keys),'plain':int(v[:,0].sum()),'bottleneck':int(v[:,1].sum()),'delta_pp':100*float(delta[:,i].mean()),'ci95_pp':ci(delta[draw,i].mean(axis=1)),'bn_wins':w,'bn_losses':l,'scene_sign_p_two_sided':sign(w,l),'sources':sources[name],'tasks':{t:{'plain':int(v[[k[0]==t for k in keys],0].sum()),'bottleneck':int(v[[k[0]==t for k in keys],1].sum())} for t in sorted({k[0] for k in keys})}}
shared=delta[draw].mean(axis=(1,2));independent=[];rng=np.random.default_rng(SEED)
for i in range(len(groups)):
 ds=rng.integers(len(keys),size=(B,len(keys)));independent.append(delta[ds,i].mean(axis=1))
independent=np.stack(independent,axis=1).mean(axis=1)
rng=np.random.default_rng(SEED);tdraw=np.concatenate([rng.choice([i for i,k in enumerate(keys) if k[0]==t],size=(B,20),replace=True) for t in sorted({k[0] for k in keys})],axis=1);task_boot=delta[tdraw].mean(axis=(1,2))
s42idx=[i for i,g in enumerate(groups) if g[2]==42]
pooled={'groups':len(groups),'unique_scenes':160,'nominal_scene_model_pairs':800,'plain_total':int(V[:,:,0].sum()),'bn_total':int(V[:,:,1].sum()),'equal_group_mean_delta_pp':100*float(delta.mean()),'primary_shared_scene_ci95_pp':ci(shared),'sensitivity_group_stratified_independent_scene_ci95_pp':ci(independent),'sensitivity_shared_scene_within_task_strata_ci95_pp':ci(task_boot),'s42_four_group_mean_delta_pp':100*float(delta[:,s42idx].mean()),'s42_shared_scene_ci95_pp':ci(delta[draw][:,:,s42idx].mean(axis=(1,2))),'group_sign':{'positive':5,'negative':0,'ties':0,'two_sided_reference_p_assuming_independent_exchangeable_groups':sign(5,0),'one_sided_reference_p_assuming_independent_exchangeable_groups':.5**5,'inferential_status':'Descriptive reference only. Same scenes and related configurations, four s42 groups and one s43; not five independent training/seed replications.'}}
nocf=rows(croot('nocf_20261110_plain_s42'));assert set(nocf)==set(keys);x=np.array([0,4,8,16,35.],float);plain=np.stack([np.array([int(nocf[k]['success']) for k in keys])]+[V[:,i,0] for i in [0,1,3,4]],axis=1);xc=x-x.mean();weights=xc/(xc@xc);scene_slope=plain@weights;beta=float(scene_slope.mean());boot_slope=scene_slope[draw].mean(axis=1);rank=np.argsort(np.argsort(plain.mean(axis=0)))+1;rho=float(np.corrcoef(np.arange(1,6),rank)[0,1]);rhos=[np.corrcoef(np.arange(1,6),p)[0,1] for p in itertools.permutations(range(1,6))];p_perm=sum(abs(z)>=abs(rho)-1e-12 for z in rhos)/len(rhos)
end=plain[:,-1]-plain[:,0]
trend={'label':'CF-pack task-coverage expansion, not pure data-volume scaling','seed42_x_nominal_pack_task_count':x.astype(int).tolist(),'seed42_plain_successes':plain.sum(axis=0).astype(int).tolist(),'n_scenes_per_point':160,'s43_separate':{'coverage8_plain_successes':int(V[:,2,0].sum()),'coverage8_bn_successes':int(V[:,2,1].sum()),'note':'Only x=8 has seed43; cannot infer a replicated seed43 coverage trend.'},'ols_slope_pp_per_additional_pack_task':100*beta,'ols_slope_pp_per_10_pack_tasks':1000*beta,'paired_shared_scene_bootstrap_slope_ci95_pp_per_10_pack_tasks':(1000*np.quantile(boot_slope,[.025,.975])).tolist(),'shared_scene_task_stratified_slope_ci95_pp_per_10_pack_tasks':(1000*np.quantile(scene_slope[tdraw].mean(axis=1),[.025,.975])).tolist(),'spearman_rho_across_5_points':rho,'exact_point_label_permutation_two_sided_p_reference':p_perm,'permutation_note':'Descriptive ordering reference only: training configurations/data sources are not randomly exchangeable. Do not read as causal or across-training-seed significance.','endpoint35_minus0_pp':100*float(end.mean()),'endpoint35_minus0_ci95_pp':ci(end[draw].mean(axis=1)),'not_monotonic':'8→16 moves 105→106; observed overall negative association, not monotonicity.','scope_note':'Task identities, task coverage, frames and sampling distribution co-vary; x=0 additionally uses base100%, versus base75%/CF25% at positive points. No pure coverage or CF-volume causal claim.'}
metadata={}
for label in ['curve4','small8','curveall']:
 p=E/'training/coverage_20261109/data_manifests'/f'{label}.json';m=json.loads(p.read_text());c=m['counts'];metadata[label]={'manifest':str(p),'nominal_pack_tasks':c['task_count'],'actual_cf_positive_tasks':len(c['actual_cf_positive_tasks']),'segments':c['segments'],'frames':c['frames']}
metadata['scale16']={'nominal_pack_tasks':16,'actual_cf_positive_tasks':14,'source':'Existing SCALEUP exposure audit; 16-task point nomenclature, not all 16 tasks positive CF.'}
out={'utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),'panel':'core160','machine':'a100-2','common_scene_count':len(keys),'matched_fields':['task','episode','seed','replicate','execute','arm','rate','candidates','select','step_limit','language'],'keys_sha256':hashlib.sha256(json.dumps(keys).encode()).hexdigest(),'bootstrap_samples':B,'numpy_seed':SEED,'per_group':per,'pooled':pooled,'plain_trend':trend,'data_metadata':metadata,'limitations':['Fixed trained checkpoints and fixed 8-task panel; scene CI does not include training seed or broader task-distribution uncertainty.','Five groups share exactly 160 scenes, not 800 independent scenes. Primary pooled CI resamples a scene jointly across all groups; independent-within-group result is only sensitivity.','Group sign reference requires independence/exchangeability not established here, hence not across-seed confirmation.','Nominal pack coverage4/8/16/35 corresponds to actual positive CF task counts4/7/14/29.']}
# Actual completed execution receipts; user-approved reuse across A100 hosts.
hostmap={'4_tasks_s42':{'plain':'a100-1','bottleneck':'a100-2'},'8_tasks_s42':{'plain':'a100-2','bottleneck':'a100-2'},'8_tasks_s43':{'plain':'a100-1','bottleneck':'a100-1'},'16_tasks_s42':{'plain':'a100-2','bottleneck':'a100-2'},'35_tasks_s42':{'plain':'a100-2','bottleneck':'a100-1'}}
out['machine']='A100 matched frozen panel; actual execution host retained per group'
for group,hosts in hostmap.items():out['per_group'][group]['execution_hosts']=hosts
sp=E/'training/cf_demos/scale16_s2000000_20261104_plus_existing_push_v1/segments.json';segs=json.loads(sp.read_text());out['data_metadata']['scale16']={'nominal_pack_tasks':len({s['task'] for s in segs}),'actual_cf_positive_tasks':len({s['task'] for s in segs if s['kind'] in ['arm','object','motion']}),'segments':len(segs),'frames':sum(s['hi']-s['lo'] for s in segs),'source':str(sp)}
out['limitations'].append('4-task and 35-task plain/bn execute on different A100 hosts under user-approved result reuse; matching scenes/protocol does not assert host-bitwise equivalence.')
(D/'TREND.json').write_text(json.dumps(out,ensure_ascii=False,indent=2)+'\n');print(json.dumps({'per_group':{k:{f:v[f] for f in ['plain','bottleneck','delta_pp','ci95_pp','bn_wins','bn_losses']} for k,v in per.items()},'pooled':pooled,'trend':trend},ensure_ascii=False))
