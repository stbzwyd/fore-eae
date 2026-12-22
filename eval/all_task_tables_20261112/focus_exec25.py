"""Present three-model execute25 totals and repeats; defer small/large juxtaposition."""
import json
from pathlib import Path
from datetime import datetime
from zoneinfo import ZoneInfo
E=Path(__file__).resolve().parents[2]
p=E/'docs/ALL_TASK_RESULTS_20261112.md';s=p.read_text();snap=json.loads((E/'validation/all_task_tables_20261112/SNAPSHOT.json').read_text());repeat=json.loads((E/'validation/core_decline_repeats_20261112/REPORT.json').read_text());models=['B0','expanded_plain','expanded_bn']
base={m:[r for r in snap['core_rows'] if r['model']==m] for m in models}
tot={m:dict(n=len(rr),successes=sum(r['success'] for r in rr)) for m,rr in base.items()};assert all(v['n']==800 for v in tot.values())
header=f"# 全任务结果逐项表\n\n更新：{datetime.now(ZoneInfo('Asia/Shanghai')).strftime('%Y-%m-%d %H:%M')} 北京时间。\n\n**执行25步原轮：8任务×100场×3模型=2400次执行，已全部完成。**这里的2400与core main_rest的五模型×480是不同的统计汇总，存在结果复用，不能相加当独立样本。\n\n"
s=header+s[s.index('数字均为'):]
start=s.index('## 2.');end=s.index('## 3.',start)
lines=['## 2. 执行25步整体成绩与追加两轮进度','','原轮每个模型都完成8任务×100场。三批20+20+60复用来源保留。','','| 模型 | 成功/800 | 成功率 |','|---|---:|---:|']
for m,label in zip(models,['B0','扩大普通','扩大双路']):
 n=tot[m]['successes'];lines.append(f'| {label} | {n}/800 | {100*n/800:.2f}% |')
lines+=['',f"扩大双路比扩大普通多{tot['expanded_bn']['successes']-tot['expanded_plain']['successes']}场，+{100*(tot['expanded_bn']['successes']-tot['expanded_plain']['successes'])/800:.3f}pp。该合计包含明显收益和退化任务，不代表每个任务都提高。",'',
'### 追加两轮复测：仅4个下降任务，执行25步','',
'这是另一批2400次执行（4任务×100场×3模型×2轮），不是所有8任务重复。固定原场景，换推理噪声。原轮和两轮分别保留，不用高分覆盖原分数。','',
'| 任务 | 轮次 | B0 | 扩大普通 | 扩大双路 | 配对双路−普通 |','|---|---:|---:|---:|---:|---:|']
completed=0
for r in repeat['rows']:
 vals=[r['outcomes'][m] for m in models];completed+=sum(map(len,vals));ids=set(vals[1])&set(vals[2]);delta=100*sum(vals[2][i]-vals[1][i] for i in ids)/len(ids) if ids else None
 lines.append('| '+' | '.join([r['task'],str(r['replicate']),*[f'{sum(v.values())}/{len(v)}' for v in vals],f'{delta:+.1f}pp（共同{len(ids)}场）' if ids else '待结果'])+' |')
lines+=['',f"追加复测已完成 **{completed}/2400** 次执行。数据源UTC：{repeat['utc']}。",'', '按用户要求，暂不在这里并列分析小数据与扩大数据；等这两轮收尾后再判断。','','新登记的execute50退化复测另计：仅5任务双路各100场，B0和普通引用历史；不混入上面的execute25结果。','']
s=s[:start]+'\n'.join(lines)+'\n'+s[end:]
s=s.replace('其它任务未满100时显示实际分母。','本轮8个任务三模型均已满100场。')
p.write_text(s)
w=E/'validation/all_task_tables_20261112';(w/'EXEC25_CURRENT_SUMMARY.json').write_text(json.dumps(dict(totals=tot,repeat_completed=completed,repeat_expected=2400,repeat_snapshot=repeat),ensure_ascii=False,indent=2)+'\n')
print(json.dumps(dict(totals=tot,repeat_completed=completed,document=str(p)),ensure_ascii=False))
