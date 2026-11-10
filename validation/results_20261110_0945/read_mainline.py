from pathlib import Path
import json,datetime
E=Path('/data/yandong.wang/workspace/fore/v2/runs/20261020_eae');W=E/'validation/p_continue_20261107';D=E/'validation/results_20261110_0945'
def read(p):
 try:return json.loads(p.read_text())
 except (OSError,ValueError):return {}
def samples(root,variant=False):
 out={}
 for p in root.glob('*/episode*/*/result.json' if variant else '*/episode*/result.json'):
  r=read(p)
  if r.get('complete'):out[(r['task'],r['episode'],r.get('seed'),r.get('variant') if variant else r.get('replicate',0))]=r
 return out
cp=W/'results/expanded_plain_core/expandedplain_20261109_core_e1_r0';cb=W/'results/expanded_core/expandedbn_20261108_core_e1_r0';plain=samples(cp);bn=samples(cb);keys=sorted(set(plain)&set(bn));core=dict(common=len(keys),plain=sum(bool(plain[k]['success']) for k in keys),bn=sum(bool(bn[k]['success']) for k in keys),bn_wins=sum(not plain[k]['success'] and bn[k]['success'] for k in keys),bn_losses=sum(plain[k]['success'] and not bn[k]['success'] for k in keys),plain_progress=read(cp/'summary.json'),bn_full=read(cb/'summary.json'),sources=[str(cp),str(cb)])
print('CORE',json.dumps({k:v for k,v in core.items() if k not in ('plain_progress','bn_full')}),flush=True)
vr={'expanded_plain':{},'expanded_bn':{}};sources={};jobs=read(W/'MANIFEST.json')['jobs']
for j in jobs:
 for model in vr:
  if 'variant_'+model+'_' in j['name']:
   vr[model].update(samples(Path(j['summary']).parent,True));sources[j['name']]=j['summary']
common=set(vr['expanded_plain'])&set(vr['expanded_bn']);variant={}
for cond in ['standard','swap']:
 ks=sorted(k for k in common if k[3]==cond);table={}
 for model in vr:
  rows=[vr[model][k] for k in ks];v=[r['verdict'] for r in rows]
  table[model]=dict(n=len(rows),task_completed=sum(x.get('original_goal_success') is True for x in v),requested_hand=sum(x.get('requested_arm_key_actions') is True for x in v),both=sum(x.get('constrained_success') is True for x in v),attribution_unknown=sum(x.get('attribution')=='unknown' for x in v))
 table['bn_wins']=sum(vr['expanded_bn'][k]['verdict'].get('constrained_success') is True and vr['expanded_plain'][k]['verdict'].get('constrained_success') is False for k in ks)
 table['bn_losses']=sum(vr['expanded_plain'][k]['verdict'].get('constrained_success') is True and vr['expanded_bn'][k]['verdict'].get('constrained_success') is False for k in ks)
 variant[cond]=table
print('VARIANT',json.dumps(variant),flush=True)
held=[]
for rep in [0,1]:
 path=Path(read(E/'validation/unseen_e0_20261106'/f'LATEST_R{rep}.json')['report']);r=read(path);held.append(dict(replicate=rep,source=str(path),status=r['status'],panels={k:dict(n=v.get('n'),successes={m:v.get('successes',{}).get(m) for m in ('expanded_plain','expanded_bn')},means={m:v.get('means',{}).get(m) for m in ('expanded_plain','expanded_bn')}) for k,v in r['panels'].items()}))
blank_roots={m:{cond:W/'results/blank'/f'{prefix}_blank_{m}_{cond}' for cond in ('original','empty')} for m,prefix in [('expanded_plain','idle1109'),('expanded_bn','idle1108')]};blank={}
for m,roots in blank_roots.items():
 a=samples(roots['original']);b=samples(roots['empty']);ks=set(a)&set(b);blank[m]=dict(common=len(ks),original=sum(bool(a[k]['success']) for k in ks),empty=sum(bool(b[k]['success']) for k in ks),full_original=read(roots['original']/'summary.json'),empty_progress=read(roots['empty']/'summary.json'),sources={k:str(v) for k,v in roots.items()})
progress={}
for j in jobs:
 if j['name'].startswith(('expandedplain_20261109_','expandedbn_20261108_')):progress[j['name']]=read(Path(j['summary']))
result=dict(utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),core=core,variant=variant,variant_sources=sources,held8=held,blank=blank,progress=progress,note='Only completed common scenes compared; no GPU/queue/G4/git action.')
(D/'SUMMARY.json').write_text(json.dumps(result,indent=2)+'\n');print('SAVED',D/'SUMMARY.json',flush=True)
