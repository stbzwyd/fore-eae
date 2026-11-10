"""Read-only CPU analysis for the closed-loop story; no simulation/inference."""
from pathlib import Path
import collections,concurrent.futures,datetime,hashlib,json,sys
import numpy as np
HERE=Path(__file__).resolve().parent; E=HERE.parents[1]
sys.path.insert(0,str(E/'eval'))
import e0_v11 as e
import cf_expert_report

def read(p):return json.loads(Path(p).read_text())
def write(n,d):(HERE/n).write_text(json.dumps(d,ensure_ascii=False,indent=2)+'\n')
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
TASKS=read(E/'validation/scaleup_20261104/EVAL_PLAN.json')['cf_unseen_tasks8']
UW=E/'validation/unseen_e0_20261106'
MODELS=['B0','plain4','plain8','bn8','plain16','bn16','plain35','bn4','bn35','nocf_plain','nocf_bn','IOQ']
def roots(m,t,r):
 if m=='B0':return UW/'results'/f'unseen1106_B0_{t}_r{r}'
 if m in ['plain16','bn16']:return UW/'results'/f"unseen1106_{'expanded_plain' if m=='plain16' else 'expanded_bn'}_{t}_r{r}"
 if m in ['plain8','bn8']:return E/'validation/p_continue_20261107/results/held8'/f"pnext1107_{'P9000' if m=='plain8' else 'bn9000'}_{t}_r{r}"
 if m in ['plain4','bn4','plain35','bn35']:
  n=f"{'curve4' if m.endswith('4') else 'curveall'}_20261109_{'plain' if m.startswith('plain') else 'bn'}_s42"
  return E/'validation/coverage_20261109/results'/n/f'{n}__held8_{t}_r{r}'
 return None

def main():
 utc=datetime.datetime.now(datetime.timezone.utc).isoformat()
 meta={}; valid=[]
 for m in MODELS:
  status=[]
  for r in [0,1]:
   for t in TASKS:
    p=roots(m,t,r);s=read(p/'summary.json') if p and (p/'summary.json').exists() else {}
    status.append(dict(task=t,replicate=r,path=str(p) if p else None,complete=s.get('complete',False),episodes=s.get('episodes')))
  meta[m]=dict(complete=all(x['complete'] for x in status),jobs=status)
  if meta[m]['complete']:valid.append(m)
 write('INPUT_STATUS.json',dict(utc=utc,models=meta,rule='Require all8 tasks and both noise repeats complete; no partial task or missing model imputation.'))
 latest=Path(read(UW/'LATEST_R0.json')['report']);full=read(latest.with_name('FULL_E0.json'))
 p90={t:d['p90'] for t,d in full['calibration']['tasks'].items()};expert={}
 for t in TASKS:
  for p in (UW/'feasibility'/t).glob('*/episode*/result.json'):
   z=read(p)
   for row in z.get('rows',[]):
    if row['kind'] in ['arm','object']:expert[z['task'],z['episode'],row['step'],row['caption']]=cf_expert_report.outcome(row)
 def load(key):
  m,r,t=key; rr,dg=e.load(str(roots(m,t,r)),expert,p90)
  return key,(rr,dg)
 keys=[(m,r,t) for m in valid for r in [0,1] for t in TASKS];loaded={}
 with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
  for i,(k,v) in enumerate(pool.map(load,keys),1):
   loaded[k]=v
   if i%8==0:print('LOADED',i,len(keys),flush=True)
 rows={}
 for m in valid:
  for r in [0,1]:
   rows[m,r]={}
   for t in TASKS:rows[m,r].update(loaded[m,r,t][0])
 step={}; panels={}; compact=[]; xrows={}
 for r in [0,1]:
  arms=[rows[m,r] for m in valid];common=sorted(set.intersection(*(set(a) for a in arms)))
  assert all(all(a[k]['row']['caption']==arms[0][k]['row']['caption'] and a[k]['row']['frames']==arms[0][k]['row']['frames'] for a in arms) for k in common)
  kept=[k for k in common if not any(a[k]['trivial'] for a in arms)]
  stepkeys=[k for k in kept if k[3]=='step']
  s=e.paired_stats(stepkeys,arms,lambda z:z['success']);s['models']=valid
  s['successes']={m:sum(rows[m,r][k]['success'] for k in stepkeys) for m in valid}
  step[str(r)]=s
  write('HELD8_STEP_VS_B0.json',dict(utc=utc,replicates=step,metric='Original step success, not whole-task success',bootstrap='Existing e0_v11 scene clusters,2000 draws,seed0; noises analyzed separately'))
  groups={
   'arm':([k for k in kept if k[3]=='arm' and all(a[k]['expert']=='followed' for a in arms)],lambda z:z['arm']),
   'object':([k for k in kept if k[3]=='object' and all(a[k]['expert']=='followed' and a[k]['end'] for a in arms)],lambda z:z['end'].get('nearer')),
   'push':([k for k in kept if k[3]=='motion' and arms[0][k]['motion_pair']=='grasp->push'],lambda z:z['motion_follow'])}
  panels[str(r)]={}
  for label,(ks,get) in groups.items():
   ks=[k for k in ks if all(get(a[k]) is not None for a in arms)]
   st=e.paired_stats(ks,arms,get);st['models']=valid;st['successes']={m:sum(get(rows[m,r][k]) for k in ks) for m in valid};panels[str(r)][label]=st
   for m in valid:
    for k in ks:
     xrows.setdefault(m,[]).append(dict(task=k[0],episode=k[1],replicate=r,panel=label,step=k[2],success=int(get(rows[m,r][k]))))
  for m in valid:
   for k in stepkeys:compact.append(dict(model=m,replicate=r,task=k[0],episode=k[1],step=k[2],success=int(rows[m,r][k]['success']),source=str(Path(rows[m,r][k]['npz']).parent/'result.json')))
 write('HELD8_PANELS.json',dict(utc=utc,replicates=panels))
 write('STEP_ROWS.json',dict(utc=utc,rows=compact))
 write('FOLLOW_ROWS.json',dict(utc=utc,rows=xrows))
 # Pool requested arm+object+push counts, carrying both noise repeats in each scene cluster.
 def cluster_ci(rr):
  scenes=sorted({(d['task'],d['episode']) for d in rr});cnt=np.zeros(len(scenes));ss=np.zeros(len(scenes));idx={k:i for i,k in enumerate(scenes)}
  for d in rr:i=idx[d['task'],d['episode']];cnt[i]+=1;ss[i]+=d['success']
  draw=np.random.default_rng(0).integers(len(scenes),size=(2000,len(scenes)));boot=ss[draw].sum(1)/cnt[draw].sum(1)
  return dict(n=len(rr),successes=sum(d['success'] for d in rr),mean=sum(d['success'] for d in rr)/len(rr),ci95=np.quantile(boot,[.025,.975]).tolist(),scenes=len(scenes))
 cores=read(E/'validation/selectivity_20261110/SOURCE_CONTRACTS.json')['models']; core_paths={m:Path(d['root']) for m,d in cores.items()}
 for m in ['plain35','bn35']:
  name=f"curveall_20261109_{'plain' if m=='plain35' else 'bn'}_s42";core_paths[m]=E/'validation/coverage_20261109/results'/name/(name+'__core160_r0')
 xy={}
 for m in MODELS:
  x=cluster_ci(xrows[m]) if m in xrows else None;y=None;root=core_paths.get(m)
  if root and (root/'summary.json').exists() and read(root/'summary.json').get('complete'):
   rr=[read(p) for p in root.glob('*/episode*/result.json')];assert len(rr)==160
   y=cluster_ci(rr)
  xy[m]=dict(follow=x,core=y,complete_point=x is not None and y is not None,core_source=str(root) if root else None)
 write('FOLLOW_EXECUTION_DATA.json',dict(utc=utc,models=xy,x_definition='Pooled successes of arm+object_endpoint+grasp_push across two noises; NOT an established composite, other motion omitted. Both noise repeats kept in each resampled scene.',y_definition='core160 original-task success; scene bootstrap,not official RoboTwin benchmark',training_seed=42,missing='NA, never zero'))
 # Existing complete training snapshots; frozen schedules are not changed.
 old=read(E/'validation/results_20261109_1000/CORE_E1_PAIRED.json');curve={}
 for m in ['P4000','bn4000','P9000','bn9000']:
  st=old['statistics'];curve[m]=dict(main_step=int(m[1:] if m.startswith('P') else m[2:]),successes=st['successes'][m],n=160,ci95=st['ci95'][m],source=old['roots'][m],total_steps=int(m[1:] if m.startswith('P') else m[2:])+1000)
 root=E/'validation/bn42_continue_20261106/eval_runtime/results/bnext_20261106_6000_e1_r0';sr=read(root/'summary.json')
 if sr.get('complete'):
  yy=cluster_ci([read(p) for p in root.glob('*/episode*/result.json')]);curve['bn6000']=dict(main_step=6000,successes=sr['successes'],n=160,ci95=yy['ci95'],source=str(root),total_steps=7000)
 write('TRAINING_CURVE.json',dict(utc=utc,models=curve,source_sha256=sha(E/'validation/results_20261109_1000/CORE_E1_PAIRED.json'),interpretation='Observed training-duration interaction; does not identify query-alignment as the cause. Separate evaluation batches/nodes, same frozen scenes.'))
 import subprocess
 subprocess.run(['/data/yandong.wang/workspace/shared/envs/starvla-a100/bin/python',str(HERE/'plot.py')],check=True)

if __name__=='__main__':main()
