"""Refresh all50 current100 results in the requested document; no dispatch changes."""
import json,hashlib
from pathlib import Path
from datetime import datetime
from zoneinfo import ZoneInfo
E=Path(__file__).resolve().parents[2]
source=E/'validation/scaleup50_x100_20261112/REPORT.json';raw=source.read_bytes();d=json.loads(raw)
rows=d['per_task']['complete100'];assert len(rows)==50
models=['B0','expanded_plain','expanded_bn'];labels=['历史B0','扩大普通','扩大双路']
full=[r for r in rows if all(r['models'][m]['completed']==100 for m in models)]
pair=d['comparisons']['complete100']['all50']['bn_minus_plain'];now=datetime.fromisoformat(d['utc']).astimezone(ZoneInfo('Asia/Shanghai')).strftime('%Y-%m-%d %H:%M')
lines=['## 3. 全50任务×100：执行50步，当前完整进度','',f'**本节数据更新时间：{now}（北京时间）。** 保持执行50步；是否另测执行25步，等用户看完再决定。','',
'这是全部50任务、每模型目标5000场。B0复用历史同协议5000场，普通与双路仍在运行。每格写成功/已完成；任务未满100时不是最终分数。表中双路−普通只取共同完成场景。','',
'### 总进度','', '| 模型 | 已完成/目标 | 自身已完成中的成功数 |','|---|---:|---:|']
for m,l in zip(models,labels):lines.append(f"| {l} | {d['completed'][m]}/5000 | {d['successes_on_own_completed'][m]} |")
lines+=['','不同模型完成场景不同，以上成功数不能直接相减。',
f"目前三模型共同完成：**{len(full)}个任务×100场**。以下同时给出已完成任务与全任务共同场景的两种阶段汇总，均不是最终50任务结果。",'',
'| 汇总口径 | 场景数/模型 | B0成功 | 普通成功 | 双路成功 | 双路−普通 |','|---|---:|---:|---:|---:|---:|']
tot={m:sum(r['models'][m]['successes'] for r in full) for m in models};nfull=100*len(full)
lines.append(f"| 三模型都满100场的{len(full)}个任务 | {nfull} | {tot['B0']} | {tot['expanded_plain']} | {tot['expanded_bn']} | {100*(tot['expanded_bn']-tot['expanded_plain'])/nfull:+.2f}pp |")
lines.append(f"| 全50任务当前普通/双路共同场景 | {pair['n']} | — | {pair['b_successes']} | {pair['a_successes']} | {pair['delta_pp']:+.2f}pp |")
lines += ['',f"后一行差值的当前配对95%区间为[{pair['ci95_pp'][0]:+.2f}, {pair['ci95_pp'][1]:+.2f}]pp；任务完成程度不均，不能替代最终每任务100场的等权主结果。",'',
'### 全部50任务逐项结果','',
'| 任务 | B0 成功/完成 | 普通 成功/完成 | 双路 成功/完成 | 共同场景数 | 双路−普通 | 进度 |','|---|---:|---:|---:|---:|---:|---|']
for r in rows:
 cells=[f"{r['models'][m]['successes']}/{r['models'][m]['completed']}" for m in models];p=r['bn_minus_plain'];status='三模型100场完成' if all(r['models'][m]['completed']==100 for m in models) else '未满100，进行中/待派工'
 lines.append('| '+' | '.join([r['task'],*cells,str(p['n']),f"{p['delta_pp']:+.1f}pp" if p['n'] else '待结果',status])+' |')
lines+=['', '仅双路补跑的5个退化任务另存于 `validation/hist50_decline_repeat_20261113/REPORT.md`；其新分数不替换本表原轮。执行25结果保留在第1–2节，不与本表合并。','',
f'来源：`validation/scaleup50_x100_20261112/REPORT.json`，SHA256 `{hashlib.sha256(raw).hexdigest()}`。','']
# Full-method comparison requested by the user: historical B0 on identical scenes.
b0_full=[r for r in rows if all(r['models'][m]['completed']==100 for m in ('B0','expanded_bn'))]
b0_total=sum(r['models']['B0']['successes'] for r in b0_full)
bn_total=sum(r['models']['expanded_bn']['successes'] for r in b0_full)
nb=100*len(b0_full);bp=d['comparisons']['complete100']['all50']['bn_minus_B0']
lines += ['### 完整方法对B0：用户指定主比较','',
'B0是官方π0.5经RoboTwin标准50任务数据微调约30000步的本地模型；扩大双路从B0出发，加入CF并继续1000+9000步训练、采用双路结构。这个对比衡量整套方案的净效果，不单独归因于结构；普通结构对照继续保留。','',
'| 比较范围（执行50步） | 同场景数 | B0成功率 | 双路成功率 | 双路−B0 |','|---|---:|---:|---:|---:|',
f"| 两者满100场的{len(b0_full)}个任务 | {nb} | {b0_total}/{nb}（{100*b0_total/nb:.2f}%） | {bn_total}/{nb}（{100*bn_total/nb:.2f}%） | {100*(bn_total-b0_total)/nb:+.2f}pp |",
f"| 全50任务当前已配对场景 | {bp['n']} | {bp['b_successes']}/{bp['n']}（{100*bp['b_successes']/bp['n']:.2f}%） | {bp['a_successes']}/{bp['n']}（{100*bp['a_successes']/bp['n']:.2f}%） | {bp['delta_pp']:+.2f}pp |",'',
'完整任务子集和全任务部分场景都不是最终5000场结论。B0全5000场的3496不能直接与双路未完成总数比较。','',
'| 已满100场任务 | B0 /100 | 双路 /100 | 双路−B0 |','|---|---:|---:|---:|']
for r in b0_full:
 a=r['models']['B0']['successes'];b=r['models']['expanded_bn']['successes']
 lines.append(f"| {r['task']} | {a} | {b} | {b-a:+d}pp |")
lines += ['', 'core8执行25步原轮另为B0 531/800、双路586/800，+6.875pp；其场景范围和执行方式不同，不与这里执行50步的全任务结果混为一个总分。','']

p=E/'docs/ALL_TASK_RESULTS_20261112.md';old=p.read_text();start=old.index('## 3.');end=old.index('## 4.',start)
snapdir=E/'validation/all_task_tables_20261112/exec50_snapshots';snapdir.mkdir(exist_ok=True)
tag=datetime.fromisoformat(d['utc']).strftime('%Y%m%dT%H%M%SZ');snapshot=snapdir/(tag+'.json')
if not snapshot.exists():snapshot.write_bytes(raw)
archive=snapdir/(tag+'_before.md')
if not archive.exists():archive.write_text(old)
text=old[:start]+'\n'.join(lines)+'\n'+old[end:]
text=text.replace('- 最终全50任务结论用两模型各100场完整结果；目前20场差值用来描述已有现象。','- 最终全50任务结论用两模型各100场完整结果；第3节已经更新为当前100场进度，满100与未满100任务分别标明。')
if len(full)==50:
 text=text.replace('全50任务×100：执行50步，当前完整进度','全50任务×100：执行50步，最终结果')
 text=text.replace('B0复用历史同协议5000场，普通与双路仍在运行。每格写成功/已完成；任务未满100时不是最终分数。','B0复用历史同协议5000场，普通与双路也已全部完成。每格写成功/完成场数。')
 text=text.replace('不同模型完成场景不同，以上成功数不能直接相减。','三模型均已完成相同的50任务×100场，可以比较最终成功率。')
 text=text.replace('以下同时给出已完成任务与全任务共同场景的两种阶段汇总，均不是最终50任务结果。','以下两行均覆盖相同的最终5000场，不是两组独立实验。')
 text=text.replace('任务完成程度不均，不能替代最终每任务100场的等权主结果。','全部任务均已满100场，这是每任务等权的最终主结果。')
 text=text.replace('完整任务子集和全任务部分场景都不是最终5000场结论。B0全5000场的3496不能直接与双路未完成总数比较。','两行均已覆盖最终5000场：扩大双路比B0低3.18pp，比同配方普通结构低2.16pp。局部任务提升未转化为全50任务平均提升。')
 text=text.replace('第3节已经更新为当前100场进度，满100与未满100任务分别标明。','第3节已经更新为全部任务各100场的最终结果。')
p.write_text(text)
print(json.dumps(dict(updated=str(p),source_beijing=now,completed=d['completed'],full_tasks=len(full),full_totals=tot,paired_delta_pp=pair['delta_pp']),ensure_ascii=False))
