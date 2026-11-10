"""Snapshot read-only comparison; completed tasks only for E0, paired scenes for E1."""
import collections, concurrent.futures, datetime, json, pathlib, sys
import numpy as np
HERE=pathlib.Path(__file__).resolve().parent; E=HERE.parents[1]
sys.path.insert(0,str(E/'eval'))
import e0_v11 as e
import cf_expert_report
def read(p):return json.loads(pathlib.Path(p).read_text())
def summary(p):return read(p/'summary.json') if (p/'summary.json').exists() else {}
def stats(arms,get):
 keys=sorted(set.intersection(*(set(a) for a in arms)))
 st=e.paired_stats(keys,arms,get)
 if st:st['successes']=[sum(get(a[k]) for k in keys if all(get(b[k]) is not None for b in arms)) for a in arms]
 return st
def core(prefix,seed):
 roots=[E/'validation/coverage_20261109/results'/f'{prefix}_{arm}_{seed}'/f'{prefix}_{arm}_{seed}__core160_r0' for arm in ['plain','bn']]
 arms=[]
 for root in roots:
  rr={}
  for p in root.glob('*/episode*/result.json'):
   d=read(p)
   if d.get('complete'):rr[d['task'],d['episode']]=d
  arms.append(rr)
 keys=set(arms[0])&set(arms[1]);bad=[]
 for k in keys:
  for f in ['seed','language','execute','replicate']:
   if arms[0][k].get(f)!=arms[1][k].get(f):bad.append([k,f])
 assert not bad,bad
 return dict(roots=list(map(str,roots)),summaries=[summary(p) for p in roots],complete=all(summary(p).get('complete') for p in roots),raw_n=list(map(len,arms)),paired=stats(arms,lambda r:r['success']),tasks=dict(collections.Counter(k[0] for k in keys)),contract_fields=['task','episode','seed','language','execute','replicate'])
def e0_group(label,source,models,root_fn):
 base=E/'validation'/source;tasks=read(base/'LATEST_R0.json')['tasks']
 full=read(pathlib.Path(read(base/'LATEST_R0.json')['report']).with_name('FULL_E0.json'))
 p90={t:d['p90'] for t,d in full['calibration']['tasks'].items()};expert={}
 for t in tasks:
  for p in (base/'feasibility'/t).glob('*/episode*/result.json'):
   d=read(p)
   for row in d.get('rows',[]):
    if row['kind'] in ['arm','object']:expert[d['task'],d['episode'],row['step'],row['caption']]=cf_expert_report.outcome(row)
 available={str(r):[t for t in tasks if all(summary(root_fn(m,t,r)).get('complete') for m in models)] for r in [0,1]}
 jobs=[(m,t,r) for r in [0,1] for t in available[str(r)] for m in models]
 def load(j):
  m,t,r=j;return j,e.load(str(root_fn(m,t,r)),expert,p90)
 loaded={}
 with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
  for i,(k,v) in enumerate(pool.map(load,jobs),1):
   loaded[k]=v
   if i%8==0:print(label,'loaded',i,len(jobs),flush=True)
 out=dict(models=models,complete=all(len(ts)==len(tasks) for ts in available.values()),common_complete_tasks=available,expected_tasks=tasks,replicates={},sources=[str(root_fn(*j)) for j in []])
 for r in [0,1]:
  arms=[]
  for m in models:
   a={}
   for t in available[str(r)]:a.update(loaded[m,t,r][0])
   arms.append(a)
  if not all(arms):continue
  common=sorted(set.intersection(*(set(a) for a in arms)))
  for k in common:
   assert all(a[k]['row']['caption']==arms[0][k]['row']['caption'] and a[k]['row']['frames']==arms[0][k]['row']['frames'] and a[k]['row']['instruction']==arms[0][k]['row']['instruction'] for a in arms)
  kept=[k for k in common if not any(a[k]['trivial'] for a in arms)]
  groups={'arm':([k for k in kept if k[3]=='arm' and all(a[k]['expert']=='followed' for a in arms)],lambda z:z['arm']), 'object':([k for k in kept if k[3]=='object' and all(a[k]['expert']=='followed' and a[k]['end'] for a in arms)],lambda z:z['end'].get('nearer')), 'original_step':([k for k in kept if k[3]=='step'],lambda z:z['success']), 'motion_all':([k for k in kept if k[3]=='motion'],lambda z:z['motion_follow']), 'push':([k for k in kept if k[3]=='motion' and arms[0][k]['motion_pair']=='grasp->push'],lambda z:z['motion_follow']), 'motion_other':([k for k in kept if k[3]=='motion' and arms[0][k]['motion_pair']!='grasp->push'],lambda z:z['motion_follow'])}
  for pair in sorted({arms[0][k]['motion_pair'] for k in kept if k[3]=='motion'}):groups['motion/'+pair]=([k for k in kept if k[3]=='motion' and arms[0][k]['motion_pair']==pair],lambda z:z['motion_follow'])
  out['replicates'][str(r)]={label:stats([{k:a[k] for k in ks} for a in arms],get) for label,(ks,get) in groups.items()}
 out['sources']=[str(root_fn(m,t,r)) for m,t,r in jobs]
 return out
def main():
 out={'utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),'notes':['E0 includes only common fully completed task×noise jobs; partial8-task results are explicitly partial.','E1 uses only common scene IDs and verifies seed/language/execute/replicate.','Intervals use existing e0_v11 2000 scene-cluster draws; separate noise repeats.']}
 out['core']={name:core(prefix,seed) for name,prefix,seed in [('curve4','curve4_20261109','s42'),('curveall35','curveall_20261109','s42'),('small8_s43','small8_20261109','s43')]}
 (HERE/'coverage_report.json').write_text(json.dumps(out,ensure_ascii=False,indent=2)+'\n');print('CORE_WRITTEN',flush=True)
 for name,prefix in [('curve4','curve4_20261109'),('curveall35','curveall_20261109')]:
  def root(m,t,r,p=prefix):
   n=f'{p}_{m}_s42';return E/'validation/coverage_20261109/results'/n/f'{n}__held8_{t}_r{r}'
  out[name+'_held8']=e0_group(name,'unseen_e0_20261106',['plain','bn'],root)
  (HERE/'coverage_report.json').write_text(json.dumps(out,ensure_ascii=False,indent=2)+'\n')
 def root(m,t,r):return E/'validation/ioq_20261109/results'/m/f'ioq1109_{m}__added8_{t}_r{r}'
 out['IOQ_added8']=e0_group('IOQ','added8_e0_20261106',['P9000','bn9000','ioq_20261109_bn32_s42'],root)
 out['finished_utc']=datetime.datetime.now(datetime.timezone.utc).isoformat();(HERE/'coverage_report.json').write_text(json.dumps(out,ensure_ascii=False,indent=2)+'\n')
 lines=['# Coverage / IOQ live result snapshot',out['utc'],'','All differences below are paired; partial panels are not final estimates.','']
 for n,d in out['core'].items():
  s=d['paired'];lines.append(f"- {n} core {'COMPLETE' if d['complete'] else 'PARTIAL'}: paired {s['successes']} / {s['n']}, delta {100*s['delta_vs_first'][1]:+.2f}pp; wins/losses {s['wins_losses'][1]}; CI {[round(100*x,2) for x in s['delta_ci95'][1]]}; raw available {d['raw_n']}.")
 for n in ['curve4_held8','curveall35_held8','IOQ_added8']:
  d=out[n];lines+=['',f"## {n}: {'COMPLETE' if d['complete'] else 'PARTIAL'}",str(d['models']),str(d['common_complete_tasks'])]
  for r,p in d['replicates'].items():
   for k,v in p.items():
    if v:lines.append(f"- r{r} {k}: {v['successes']} / {v['n']}; delta vs first {[round(100*x,2) for x in v['delta_vs_first']]}; CI {[[round(100*x,2) for x in ci] for ci in v['delta_ci95']]}.")
 (HERE/'coverage_report.md').write_text('\n'.join(lines)+'\n');print('DONE',out['finished_utc'],flush=True)
if __name__=='__main__':main()
