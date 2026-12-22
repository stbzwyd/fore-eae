"""Report every round separately; no best-of-repeat selection."""
import json
from pathlib import Path
from datetime import datetime,timezone
E=Path(__file__).resolve().parents[2];W=E/'validation/core_decline_repeats_20261112'
def read(p):
 try:return json.loads(Path(p).read_text())
 except FileNotFoundError:return {}
def collect():
 m=read(W/'MANIFEST.json');rows=[];lines=['# 下降任务：两轮新噪声复测','',f'更新UTC：{datetime.now(timezone.utc).isoformat()}','同一100场景、固定权重、执行25；rep1和rep2是推理噪声重复，不是训练seed。原rep0保留，三轮分别报告，不挑最好一轮。','','| 任务 | 轮次 | B0 | 扩大普通 | 扩大瓶颈 | 共同场景数 | 瓶颈−普通 | 胜/负 |','|---|---:|---:|---:|---:|---:|---:|---:|'];errors=[];states={}
 for t in m['task_hosts']:
  for rep in (1,2):
   outcomes={}
   for model in ('B0','expanded_plain','expanded_bn'):
    j=next(j for j in m['jobs'] if j['task']==t and j['model']==model and j['replicate']==rep);d=read(j['descriptor']);vals={}
    for p in (Path(d['out'])/t).glob('episode*/result.json'):
     r=read(p)
     if r.get('complete'):
      assert r['replicate']==rep and r['execute']==25 and r['checkpoint']==j['checkpoint']
      vals[r['episode']]=int(r['success'])
    outcomes[model]=vals;term=read(W/'jobs'/j['name']/'TERMINAL.json');states[j['name']]=term.get('status','NOT_TERMINAL')
    if term.get('status')=='FAILED':errors.append(dict(job=j['name'],terminal=term))
   ids=set(outcomes['expanded_plain'])&set(outcomes['expanded_bn']);ds=[outcomes['expanded_bn'][e]-outcomes['expanded_plain'][e] for e in ids]
   delta=100*sum(ds)/len(ds) if ds else None
   rows.append(dict(task=t,replicate=rep,outcomes=outcomes,n_paired=len(ids),wins=ds.count(1),losses=ds.count(-1),delta_pp=delta))
   cells=[f'{sum(o.values())}/{len(o)}' for o in outcomes.values()]
   lines.append('| '+' | '.join([t,str(rep),*cells,str(len(ids)),f'{delta:+.1f}pp' if delta is not None else '待结果',f'{ds.count(1)}/{ds.count(-1)}'])+' |')
 complete=all(v=='COMPLETE' for v in states.values());terminal=all(v in ('COMPLETE','FAILED','PAUSED_BY_USER') for v in states.values())
 obj=dict(utc=datetime.now(timezone.utc).isoformat(),complete=complete,terminal=terminal,rows=rows,states=states,errors=errors)
 for name,content in [('REPORT.json',json.dumps(obj,indent=2)+'\n'),('REPORT.md','\n'.join(lines)+'\n')]:
  p=W/(name+'.tmp');p.write_text(content);p.replace(W/name)
 if terminal and not (W/'FINAL_REPORT_READY.json').exists():
  (W/'FINAL_REPORT_READY.json').write_text(json.dumps(dict(utc=obj['utc'],complete=complete,report=str(W/'REPORT.md')),indent=2)+'\n')
  with (E/'docs/G4_PROGRESS.md').open('a') as f:f.write('\n\n下降任务两轮噪声复测队列已到终态，complete='+str(complete)+'；结果见 validation/core_decline_repeats_20261112/REPORT.md，所有结果保留。\n')
 return obj
if __name__=='__main__':collect()
