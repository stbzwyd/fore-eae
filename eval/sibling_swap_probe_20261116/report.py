import json,datetime,random,statistics
from pathlib import Path
H=Path(__file__).resolve().parent;E=H.parents[1];W=E/'validation/sibling_swap_probe_20261116'
def read(p):return json.loads(p.read_text()) if p.exists() else {}
def stats(rows):
 groups={}
 for r in rows:
  if r['ratio'] is not None:groups.setdefault((r['task'],r['episode']),[]).append(r['ratio'])
 if not groups:return dict(n=0,median=None,ci95=None)
 values=[v for vs in groups.values() for v in vs];keys=list(groups);rng=random.Random(1116);boot=sorted(statistics.median([v for key in rng.choices(keys,k=len(keys)) for v in groups[key]]) for _ in range(2000))
 return dict(n=len(values),scenes=len(keys),median=statistics.median(values),ci95=[boot[49],boot[1949]],bootstrap='scene clusters; retain 3 frames and sibling comparisons together')
def collect():
 panel=read(W/'PANEL.json');out={};allrows={};lines=['# 姊妹任务指令互换：仅离线动作敏感度','','比值 = 原/互换指令的前25步14维动作L2差 ÷ 原指令换噪声的L2差。它不等于正确执行率。','','|模型|已推理条数|姊妹任务中位比值|不同画面对照中位比值|','|---|---:|---:|---:|']
 for m in panel['models']:
  p=W/'results'/m/'rows.jsonl';rows=[json.loads(l) for l in p.read_text().splitlines() if l.strip()] if p.exists() else []
  allrows[m]=rows
  a=stats([r for r in rows if not r['control']]);b=stats([r for r in rows if r['control']]);out[m]=dict(rows=len(rows),sibling=a,control=b,per_direction={t+'->'+s:stats([r for r in rows if r['task']==t and r['sibling']==s]) for pair in panel['pairs'] for t,s in [pair,pair[::-1]]})
  lines.append(f"|{m}|{len(rows)}/900|{a['median']}|{b['median']}|")
 paired={}
 for a,b in [('expanded_bn','expanded_plain'),('bn9000','P9000')]:
  ar={(r['task'],r['sibling'],r['episode'],r['frame']):r for r in allrows[a] if r['ratio'] is not None}
  br={(r['task'],r['sibling'],r['episode'],r['frame']):r for r in allrows[b] if r['ratio'] is not None}
  dr=[dict(ar[k],ratio=ar[k]['ratio']-br[k]['ratio']) for k in sorted(ar.keys()&br.keys())]
  paired[a+'-minus-'+b]=dict(sibling=stats([r for r in dr if not r['control']]),control=stats([r for r in dr if r['control']]),metric='median paired per-observation ratio difference, not difference of medians')
 result=dict(paired=paired,utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),models=out,inputs={t:read(W/'inputs'/t/'PROGRESS.json') for t in panel['tasks']},missing_inputs_reported=True,first_grasp_metric='omitted: cannot infer physical grasp target reliably from offline joint chunks')
 (W/'REPORT.json').write_text(json.dumps(result,indent=2));(W/'REPORT.md').write_text('\n'.join(lines)+'\n');return result
if __name__=='__main__':collect()
