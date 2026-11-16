"""Selected cases outside the unchanged primary table; no best-of-noise merging."""
import datetime,hashlib,json,os,time
from pathlib import Path
H=Path(__file__).resolve().parent;E=H.parents[1];W=E/'validation/selected_cases_20261116';S=E/'validation/scaleup50_x100_20261112';B=E.parent/'20261019_pi05_control_confirmation/evaluation/checkpoint030000_all50_100'
DOC=E/'docs/SELECTED_WORST_BEST_CASES_20261116.md'
def read(p):return json.loads(Path(p).read_text())
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def atomic(p,text):
 p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);tmp=p.with_name(p.name+f'.{os.getpid()}.tmp');tmp.write_text(text);tmp.replace(p)
def build():
 from all_task_backfill import append_completed
 append_completed()
 source=S/'REPORT.json';report=read(source);table=report['per_task']['complete100'];assert len(table)==50 and all(all(x['models'][m]['completed']==100 for m in ['B0','expanded_plain','expanded_bn']) for x in table)
 count=lambda x,m:x['models'][m]['successes']
 gain=lambda x:min(count(x,'expanded_bn')-count(x,'B0'),count(x,'expanded_bn')-count(x,'expanded_plain'))
 groups={'相对两种基线都有优势的瓶颈任务':sorted([x for x in table if gain(x)>0],key=lambda x:(-gain(x),x['task']))[:8], 'B0成功率最低的8个任务':sorted(table,key=lambda x:(count(x,'B0'),x['task']))[:8], '普通结构成功率最低的8个任务':sorted(table,key=lambda x:(count(x,'expanded_plain'),x['task']))[:8], '瓶颈绝对成功率最高的8个任务':sorted(table,key=lambda x:(-count(x,'expanded_bn'),x['task']))[:8]}
 now=datetime.datetime.now(datetime.timezone(datetime.timedelta(hours=8))).strftime('%Y-%m-%d %H:%M 北京')
 lines=['# B0 / 普通 worst case 与瓶颈 best case（主表之外）','',f'更新时间：{now}。用户指定的事后挑选展示表。','', '统一使用原轮50任务×100、execute50、rep0；每格为成功数/100，也等于百分比。这里的普通、瓶颈都是扩大数据s42模型。先展示相对优势，再分别列绝对高低排名。排名相同时按任务名排序。','', '“任务最差/最好”与“同一场景里基线失败、瓶颈成功”分开。按用户最新要求，新增下面的跨轮次最低基线/最高瓶颈表；其后仍保留原轮排名与同轮视频。原完整主表不改。']
 from extrema import render
 extreme_lines,extreme_data=render(table)
 lines+=extreme_lines
 for title,rows in groups.items():
  lines+=['','## '+title,'','|任务|B0 /100|普通 /100|瓶颈 /100|瓶颈−B0 pp|瓶颈−普通 pp|','|---|---:|---:|---:|---:|---:|']
  for r in rows:
   b,p,n=[count(r,m) for m in ['B0','expanded_plain','expanded_bn']];lines.append(f"|{r['task']}|{b}|{p}|{n}|{n-b:+d}|{n-p:+d}|")
 lines+=['','绝对高分可能只是三模型都能做好的简单任务；展示结构差异优先看第一张表及下面同场景三模型视频。']
 data={m:{} for m in ['B0','expanded_plain','expanded_bn']}
 baseline=read(B/'summary.json');assert sha(B/'summary.json')==read(S/'BASELINE_REUSE.json')['sha256']
 for r in baseline['rows']:data['B0'][(r['task'],r['episode'])]=dict(r,path=r['result_path'])
 for j in read(S/'MANIFEST.json')['jobs']:
  for r in read(j['summary']).get('rows',[]):
   key=(j['task'],r['episode']);assert key not in data[j['model']];data[j['model']][key]=r
 candidates=[]
 for key in sorted(data['expanded_bn']):
  rows={m:data[m][key] for m in data};assert len({r['seed'] for r in rows.values()})==1
  if rows['expanded_bn']['success'] and not rows['B0']['success'] and not rows['expanded_plain']['success']:
   candidates.append(dict(task=key[0],episode=key[1],seed=rows['B0']['seed'],replicate=0,results={m:dict(success=r['success'],result=r['path'],video=r.get('video',str(Path(r['path']).with_name('evaluation.mp4')))) for m,r in rows.items()}))
 lines+=['','## 同场景三模型：B0失败、普通失败、瓶颈成功','',f'全50任务原轮共找到 **{len(candidates)} 个**此类结果标签候选。以下按第一张表的任务顺序，每任务取episode最小的前2个；不是按肉眼视频观感排名，动作失败原因尚未逐条盲审。完整候选及结果来源保存在JSON。','','|任务 / episode / seed|B0|普通|瓶颈|B0视频|普通视频|瓶颈视频|','|---|---|---|---|---|---|---|']
 selected=[]
 for task in [x['task'] for x in groups['相对两种基线都有优势的瓶颈任务']]:
  for case in [x for x in candidates if x['task']==task][:2]:
   selected.append(case);links=[]
   for m in data:
    path=Path(case['results'][m]['video']);links.append(f'[视频]({path})' if path.is_file() else '视频缺失；见JSON结果路径')
   lines.append('|'+f"{task} / {case['episode']:03d} / {case['seed']}|失败|失败|成功|"+'|'.join(links)+'|')
 lines+=['','## 新rep1复测：独立列出，不挑最高轮次','', 'B0没有跑rep1，不填成0、不混用原轮冒充同噪声结果。正在运行的普通/瓶颈只按双方共同完成场景计分。','','|任务|双方共同完成|普通成功|瓶颈成功|瓶颈−普通 pp|状态|','|---|---:|---:|---:|---:|---|']
 rm=read(E/'validation/bigdiff_rep1_20261116/MANIFEST.json')
 for task in rm['tasks']:
  rows={}
  for model in ['expanded_plain','expanded_bn']:
   j=next(j for j in rm['jobs']+rm['reused'] if j['task']==task and j['model']==model)
   path=Path(j['summary']);summ={}
   for attempt in range(3):
    try:
     summ=read(path);break
    except FileNotFoundError:
     time.sleep(.2)
   rows[model]={r['episode']:r for r in summ.get('rows',[])}
  ids=sorted(rows['expanded_plain'].keys()&rows['expanded_bn'].keys());n=len(ids)
  for i in ids:assert rows['expanded_plain'][i]['seed']==rows['expanded_bn'][i]['seed']
  p=sum(rows['expanded_plain'][i]['success'] for i in ids);b=sum(rows['expanded_bn'][i]['success'] for i in ids)
  delta=f'{100*(b-p)/n:+.1f}' if n else '—'
  lines.append(f'|{task}|{n}/100|{p if n else "—"}|{b if n else "—"}|{delta}|'+('完成' if n==100 else '进行中，不参与原轮排名')+'|')
 lines+=['','来源：`validation/scaleup50_x100_20261112/REPORT.json`与逐场summary；历史B0的`checkpoint030000_all50_100/summary.json`；新复测`validation/bigdiff_rep1_20261116/`。','', '本表只作用户挑选案例和任务分析；全50任务的总体结论仍以[完整主表](ALL_TASK_RESULTS_20261112.md)为准。']
 result=dict(cross_repeat_extrema=extreme_data,updated=now,primary_report=str(source),primary_report_sha256=sha(source),baseline_summary_sha256=sha(B/'summary.json'),selection='Post-hoc requested display; original rep0 only; top8 task lists; first2 episode indices per advantaged task',rankings=groups,all_three_way_cases=candidates,displayed_cases=selected,primary_results_unchanged=True)
 atomic(W/'CASES_AND_RANKINGS.json',json.dumps(result,ensure_ascii=False,indent=2)+'\n');atomic(DOC,'\n'.join(lines)+'\n');return result
if __name__=='__main__':
 r=build();print(json.dumps(dict(status='WRITTEN',path=str(DOC),all_cases=len(r['all_three_way_cases']),displayed=len(r['displayed_cases'])),ensure_ascii=False))
