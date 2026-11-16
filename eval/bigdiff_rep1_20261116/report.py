"""All paired repetitions and all discordant illustrative cases, never best-of."""
import datetime,random
from pathlib import Path
from protocol import W,E,read,atomic

def collect():
 m=read(W/'MANIFEST.json');rows=[];cases=[]
 original=read(E/'validation/scaleup50_x100_20261112/MANIFEST.json')['jobs']
 lines=['# 12任务rep1：原主表不替换','','|任务|plain 成功/完成|bn 成功/完成|共同场景|bn赢/输|差值pp（95%CI）|','|---|---:|---:|---:|---:|---|']
 for task in m['tasks']:
  summaries={}
  for model in ['expanded_plain','expanded_bn']:
   j=next((j for j in m['jobs']+m['reused'] if j['task']==task and j['model']==model),None)
   summaries[model]=read(j['summary'])
  rr={k:{r['episode']:r for r in s.get('rows',[])} for k,s in summaries.items()}
  common=sorted(set(rr['expanded_plain'])&set(rr['expanded_bn']));diff=[]
  for ep in common:
   a,b=rr['expanded_plain'][ep],rr['expanded_bn'][ep];assert a['seed']==b['seed'];diff.append(int(b['success'])-int(a['success']))
   if a['success']!=b['success']:
    cases.append(dict(task=task,episode=ep,replicate=1,type='illustrative_good' if b['success'] else 'illustrative_bad',plain_video=str(Path(a['path']).with_name('evaluation.mp4')),bn_video=str(Path(b['path']).with_name('evaluation.mp4')),plain_host=a.get('actual_host'),bn_host=b.get('actual_host')))
  ci=None;delta=None
  if diff:
   delta=100*sum(diff)/len(diff);rng=random.Random(1116);boot=sorted(100*sum(rng.choices(diff,k=len(diff)))/len(diff) for _ in range(2000));ci=[boot[49],boot[1949]]
  row=dict(task=task,models={k:dict(successes=s.get('successes',0),completed=s.get('episodes',0)) for k,s in summaries.items()},paired_n=len(common),wins=diff.count(1),losses=diff.count(-1),delta_pp=delta,ci95=ci);rows.append(row)
  vals=[task,*[f"{s.get('successes',0)}/{s.get('episodes',0)}" for s in summaries.values()],str(len(common)),f"{diff.count(1)}/{diff.count(-1)}",str(delta)+' '+str(ci)];lines.append('| '+' | '.join(vals)+' |')
  # Original phases have distinct summaries; retain every illustrative pair.
  orig_rows={}
  for model in ['expanded_plain','expanded_bn']:
   orig_rows[model]={}
   for j in original:
    if j['task']==task and j['model']==model:
     for r in read(j['summary']).get('rows',[]):orig_rows[model][r['episode']]=r
  for ep in sorted(set(orig_rows['expanded_plain'])&set(orig_rows['expanded_bn'])):
   a,b=orig_rows['expanded_plain'][ep],orig_rows['expanded_bn'][ep]
   if a['success']!=b['success']:
    cases.append(dict(task=task,episode=ep,replicate=0,type='illustrative_good' if b['success'] else 'illustrative_bad',plain_video=str(Path(a['path']).with_name('evaluation.mp4')),bn_video=str(Path(b['path']).with_name('evaluation.mp4'))))
 complete=all(x['paired_n']==100 for x in rows)
 out=dict(utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),complete=complete,rows=rows,illustrative_only=True,reused_bn_jobs=5,original_main_table_unchanged=True)
 atomic(W/'REPORT.json',out);atomic(W/'CASES.json',dict(cases=cases,selection='All paired discordances; both repeats retained; illustrative, not evidence of overall gain'))
 p=W/'REPORT.md.tmp';p.write_text('\n'.join(lines)+'\n');p.replace(W/'REPORT.md');return out
if __name__=='__main__':collect()
