"""CPU-only snapshot: core100 reuse, core main-rest, and execute50 first20."""
import json, hashlib
from pathlib import Path
from datetime import datetime, timezone
E=Path(__file__).resolve().parents[2]
def read(p):return json.loads(Path(p).read_text())
core=read(E/'validation/core_mainrest480_20261112/MANIFEST.json')
old=read(E/'validation/exec25_oldscene_20261111/MANIFEST.json')
roots=read(E/'validation/core_protocol_review_20261112/REPORT.json')['original_core_roots']
scale_path=E/'validation/scaleup50_x100_20261112/REPORT.json'
scale_bytes=scale_path.read_bytes(); scale=json.loads(scale_bytes)
models=['B0','expanded_plain','expanded_bn']; tasks=sorted({j['task'] for j in core['jobs']})
now=datetime.now(timezone.utc).isoformat(); evidence=[]; outcomes={}; rest={}
for task in tasks:
 outcomes[task]={};rest[task]={}
 for model in ['B0','expanded_plain','expanded_bn','P9000','bn9000']:
  j=next(j for j in core['jobs'] if j['task']==task and j['model']==model);d=read(j['descriptor']); scenes=read(Path(d['scene_panel'])/(task+'.json'))['accepted']
  rest[task][model]={}
  if model in models:
   oj=next(j for j in old['jobs'] if j['task']==task and j['model']==model); od=read(oj['descriptor']);outcomes[task][model]={}
  for ep in range(100 if model in models else 60):
   if model not in models:ep+=40
   if ep<20:p=Path(od['out'])/'episodes'/task/f'episode{ep:03d}'/'result.json';stage='oldscene25'
   elif ep<40:p=Path(roots[model])/task/f'episode{ep:03d}'/'result.json';stage='original_core'
   else:p=Path(d['out'])/task/f'episode{ep:03d}'/'result.json';stage='mainrest'
   if not p.exists():continue
   raw=p.read_bytes();r=json.loads(raw)
   if not r.get('complete'):continue
   assert r['task']==task and r['episode']==ep and r['seed']==scenes[ep]['seed'] and r['language']==scenes[ep]['language']
   assert r['checkpoint']==j['checkpoint'] and r.get('execute',r.get('execute_steps'))==25
   success=int(bool(r['success']))
   if model in models:outcomes[task][model][ep]=success
   if ep>=40:rest[task][model][ep]=success
   evidence.append(dict(task=task,model=model,episode=ep,success=success,source=str(p),batch=stage,sha256=hashlib.sha256(raw).hexdigest()))
def count(o):return f'{sum(o.values())}/{len(o)}' if o else '待运行'
def pair(a,b):
 ids=set(a)&set(b)
 if not ids:return '—'
 dif=[a[i]-b[i] for i in ids]
 return f'{100*sum(dif)/len(ids):+.1f}pp（{len(ids)}场；{dif.count(1)}胜/{dif.count(-1)}负）'
lines=['# 全任务结果逐项表：2026-11-12 快照','',f'生成时间（UTC）：{now}。这是当前快照，正在运行的结果尚未齐全。','',
'数字均为成功场数/已完成场数；缺失不计失败。差值只用同场景配对结果。上涨、持平和下降全部保留。', '',
'## 1. Core 8任务：执行25步，三模型各目标100场','',
'与刚才三任务100场使用同一汇总方式：旧场景20 + 原core20 + main_rest60。已有结果复用，并非重新独立跑100场。其它任务未满100时显示实际分母。','',
'| 任务 | B0 | 扩大普通 | 扩大瓶颈 | 瓶颈−普通（共同场景） | 状态 |','|---|---:|---:|---:|---|---|']
for t in tasks:
 o=outcomes[t];status='三模型均满100' if all(len(o[m])==100 for m in models) else '未齐，部分结果'
 lines.append('| '+ ' | '.join([t,*[count(o[m]) for m in models],pair(o['expanded_bn'],o['expanded_plain']),status])+' |')
lines+=['','## 2. 本次独立复核 main_rest60：五个模型','',
'这是core2400：5个模型 × 8任务 × 60场。只展示ep40–99，不把前面已用过的40场当成新确认样本。小数据指旧8任务CF配方；扩大指16任务范围CF配方。两组普通/瓶颈均完成1000+9000步训练。','',
'| 任务 | B0 | 小普通 P9000 | 小瓶颈 bn9000 | 扩大普通 | 扩大瓶颈 | 小瓶颈−小普通 | 扩大瓶颈−扩大普通 |','|---|---:|---:|---:|---:|---:|---|---|']
for t in tasks:
 o=rest[t];lines.append('| '+' | '.join([t,*[count(o[m]) for m in ['B0','P9000','bn9000','expanded_plain','expanded_bn']],pair(o['bn9000'],o['P9000']),pair(o['expanded_bn'],o['expanded_plain'])])+' |')
lines+=['','## 3. 全50任务：执行50步，首20场比较','',
f"报告源更新时间（UTC）：{scale['utc']}。这组和上面的执行25步分开。这里三列均为首20场的对应结果，B0不拿100场与另外两模型20场直接相减。",'',
'50×100仍在推进；后80场遵守既定确认集流程，本表不提前展开尚未解锁的确认集成绩。以下列全50个任务，不只列提升大的任务。','',
'| 任务 | B0（首20） | 扩大普通（首20） | 扩大瓶颈（首20） | 瓶颈−普通（共同场景） | 状态 |','|---|---:|---:|---:|---|---|']
rows=scale['per_task']['first20'];assert len(rows)==50
for row in rows:
 cells=[]
 for m in models:
  v=row['models'][m];cells.append(f"{v['successes']}/{v['completed']}" if v['completed'] else '待运行')
 p=row['bn_minus_plain'];delta=f"{p['delta_pp']:+.1f}pp（{p['n']}场；{p['wins']}胜/{p['losses']}负）" if p.get('n') else '—'
 status='首20已齐；100场未定稿' if all(row['models'][m]['completed']==20 for m in models) else '首20未齐'
 lines.append('| '+' | '.join([row['task'],*cells,delta,status])+' |')
lines+=['','## 4. 如何看这张表','',
'- 按铃、按闹钟是当前core100最明显的增益；锤子接近天花板，瓶颈对普通只有1pp。',
'- 交接、移动物体等任务也有持平或下降，不能把三个选定任务的增益推成全50任务普遍增益。',
'- 最终全50任务结论用两模型各100场完整结果；目前20场差值用来描述已有现象。',
'- 本次仅CPU汇总，没有新增训练、评测、改成功判据或删除失败结果。','',
'## 来源与复现','',
'- core100冻结场景：`eval/scene_manifest_20261029_100pt/panels/`。',
'- core三任务已完成100场：`validation/core_three100_20261112/REPORT.json`。',
'- core新增60场：`validation/core_mainrest480_20261112/MANIFEST.json`。',
'- 旧场景20场：`validation/exec25_oldscene_20261111/MANIFEST.json`。',
'- 原core20场根路径：`validation/core_protocol_review_20261112/REPORT.json` 的 `original_core_roots`。',
'- 全50任务：`validation/scaleup50_x100_20261112/REPORT.json`。',
'- 本快照逐场来源和SHA：`validation/all_task_tables_20261112/SNAPSHOT.json`。',
'- 更新命令（在E目录）：`python3 eval/all_task_tables_20261112/summarize.py`。']
w=E/'validation/all_task_tables_20261112';w.mkdir(exist_ok=True)
(w/'SNAPSHOT.json').write_text(json.dumps(dict(utc=now,core_rows=evidence,scale_source=str(scale_path),scale_sha256=hashlib.sha256(scale_bytes).hexdigest(),scale_first20=rows),ensure_ascii=False,indent=2)+'\n')
p=E/'docs/ALL_TASK_RESULTS_20261112.md';p.write_text('\n'.join(lines)+'\n');print(p);print('\n'.join(lines[8:23]))

if all(len(outcomes[t][m])==100 for t in tasks for m in models):
    import runpy
    runpy.run_path(str(E/'eval/all_task_tables_20261112/focus_exec25.py'),run_name='__main__')

import runpy
runpy.run_path(str(E/'eval/all_task_tables_20261112/update_exec50.py'),run_name='__main__')
