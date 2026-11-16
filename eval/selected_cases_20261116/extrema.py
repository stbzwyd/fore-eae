"""User-requested cross-repeat extrema: descriptive selection, not paired evidence."""
import json
from pathlib import Path
E=Path(__file__).resolve().parents[2]
def read(p):return json.loads(Path(p).read_text())
def render(table):
 root=E/'validation/bigdiff_rep1_20261116';manifest=read(root/'MANIFEST.json')
 original=read(E/'validation/scaleup50_x100_20261112/MANIFEST.json')
 cps={m:next(j['checkpoint'] for j in original['jobs'] if j['model']==m) for m in ['expanded_plain','expanded_bn']}
 pools={r['task']:{m:[dict(score=r['models'][m]['successes'],replicate=0,n=100,source=str(E/'validation/scaleup50_x100_20261112/REPORT.json'))] for m in ['B0','expanded_plain','expanded_bn']} for r in table}
 pending=[]
 for j in manifest['jobs']+manifest['reused']:
  try:s=read(j['summary'])
  except FileNotFoundError:
   pending.append(dict(task=j['task'],model=j['model']));continue
  if not(s.get('complete') and s.get('episodes')==100):
   pending.append(dict(task=j['task'],model=j['model'],completed=s.get('episodes',0)));continue
  d=read(j['descriptor']);assert d['checkpoint']==cps[j['model']] and d['replicate']==1 and d['execute_steps']==50 and d['episodes']==list(range(100))
  assert len(s['rows'])==100 and {r['episode'] for r in s['rows']}==set(range(100))
  pools[j['task']][j['model']].append(dict(score=s['successes'],replicate=1,n=100,source=j['summary'],descriptor=j['descriptor']))
 result=[]
 for task,models in pools.items():
  chosen={m:sorted(options,key=lambda x:((-x['score'] if m=='expanded_bn' else x['score']),x['replicate']))[0] for m,options in models.items()}
  result.append(dict(task=task,chosen=chosen,available_rounds={m:len(v) for m,v in models.items()},all_rounds=models,selected_gap_bn_plain=chosen['expanded_bn']['score']-chosen['expanded_plain']['score'],selected_gap_bn_B0=chosen['expanded_bn']['score']-chosen['B0']['score']))
 result.sort(key=lambda r:(-r['selected_gap_bn_plain'],-r['selected_gap_bn_B0'],r['task']))
 lines=['','## 用户指定：最低基线 × 最高瓶颈（跨轮次极值拼接）','', '**每任务分别选B0最低、普通最低、瓶颈最高；括号标来源轮次。** 只取execute50、同一100场景、同一checkpoint的已完成轮次。同分选较早轮次。B0当前只有r0，不虚构额外轮次。','', '这是非对称、事后选择的展示结果，会放大瓶颈相对优势；不是同轮配对比较，不给它套配对置信区间或显著性，不替换主表。差值列表示“选出的最高分−选出的最低分”。','', '|任务|B0最低 /100（轮次）|普通最低 /100（轮次）|瓶颈最高 /100（轮次）|极值差：瓶颈−B0 pp|极值差：瓶颈−普通 pp|可选轮数 B0/普通/瓶颈|','|---|---:|---:|---:|---:|---:|---|']
 for r in result:
  cols=[r['task']]+[f"{r['chosen'][m]['score']}（r{r['chosen'][m]['replicate']}）" for m in ['B0','expanded_plain','expanded_bn']]+[f"{r['selected_gap_bn_B0']:+d}",f"{r['selected_gap_bn_plain']:+d}",'/'.join(str(r['available_rounds'][m]) for m in ['B0','expanded_plain','expanded_bn'])]
  lines.append('| '+' | '.join(cols)+' |')
 lines+=['',f'尚未纳入的未完成模型×任务轮次：{len(pending)}。跑满100场后自动参与各自min/max选择；部分完成结果不外推成百分制极值。','']
 return lines,dict(rule='B0=min, plain=min, bn=max over eligible complete repeats; intentionally asymmetric posthoc display',rows=result,pending=pending,not_paired=True,primary_results_unchanged=True)
