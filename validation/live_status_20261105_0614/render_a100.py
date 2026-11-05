"""Render the immutable read-only snapshot with matched denominators."""
from pathlib import Path
import json
HERE=Path(__file__).resolve().parent
p=HERE/'RESULTS_A100.json';d=json.loads(p.read_text())
lines=['# 实验结果快照（2026-11-05）','',f'本机读取开始时间（UTC）：{d["utc"]}。A100-3原始结果逐场配对；主线H20完整E0引用已完成的历史快照，不把旧E1缓存当当前结果。','',
'## A100最新完整步骤评测','', 'E4与press各自只和同机、同一组场景的对应FM比较；两表训练种子不同，不直接横比成功数。']
labels={'arm':'换手（专家可行子集）','object_endpoint':'换物体（结束状态）','grasp_push':'抓→推','remaining_motion':'其余动作','all_motion':'全部动作','step':'原步骤执行'}
for key,title in [('e0_e4','E4 w0.1，seed42'),('e0_press','press配方，seed43')]:
 r=d[key];names=r['names'];base,method=names
 lines+=['',f'### {title}：{r["status"]}', '',f'两模型各完成160/160场；共同场景{r["common_scenes"]}。','', '| 面板 | FM | 方法 | 差值 | 配对95% CI | 赢/输 |','|---|---:|---:|---:|---:|---:|']
 for panel,label in labels.items():
  x=r['panels'][panel];n=x['n'];succ=x['successes'];ci=x['delta_ci95'][method];wl=x['wins_losses'][method]
  lines.append(f'| {label} | {succ[base]}/{n} | {succ[method]}/{n} | {100*x["delta_vs_first"][method]:+.2f}pp | [{100*ci[0]:+.2f}, {100*ci[1]:+.2f}]pp | {wl[0]}/{wl[1]} |')
 lines+=['','| 动词对 | FM | 方法 | 差值 |','|---|---:|---:|---:|']
 for pair,x in r['motion_by_pair'].items():
  lines.append(f'| {pair} | {x["successes"][base]}/{x["n"]} | {x["successes"][method]}/{x["n"]} | {100*x["delta_vs_first"][method]:+.2f}pp |')
 lines+=['',f'原始运行：`{base}`、`{method}`。']
lines+=['','## A100整任务配对','','CFG是screen2（episode20–39）；E4是original（episode0–19），两组FM分数不可互换。','', '| 比较 | 状态 | 共同场景 | FM | 方法 | 差值 | 配对95% CI | 赢/输 |','|---|---|---:|---:|---:|---:|---:|---:|']
progress_notes=[]
for key,label in [('e1_cfg','CFG1.5 screen2'),('e1_e4','E4 w0.1 original')]:
 r=d[key];a,b=r['names'];x=r['stats'];ci=x['delta_ci95'][b];wl=x['wins_losses'][b]
 lines.append(f'| {label} | {r["status"]} | {x["n"]} | {x["successes"][a]} | {x["successes"][b]} | {100*x["delta_vs_first"][b]:+.2f}pp | [{100*ci[0]:+.2f}, {100*ci[1]:+.2f}]pp | {wl[0]}/{wl[1]} |')
 for name,pr in r['own_progress'].items():progress_notes.append(f'`{name}`：完成{pr["completed"]}、成功{pr["successes"]}。')
lines+=['',*progress_notes,'','E4未完成场景不补零；表中只报共同场景。CFG该批次点估计下降小于5pp，但区间仍跨越多种效应，不能据此声称已证明非退化。旧线按既定决定收尾，不因单批结果自动重开调参。']
for key,title in [('bottleneck_s43_confirmation','主线瓶颈双种子，H20同批完整E0'),('aux9000_old_craftdev','旧CRAFT批AUX9000，H20同批完整E0')]:
 r=d['historical_complete_e0'][key];models=list(r['combined']['arm']['successes'])
 lines+=['',f'## {title}','',f'来源：`{r["source"]}`；原快照时间 {r["source_utc"]}；批次 `{r["batch"]}`。只引用其已完成E0。','', '| 面板 | 分母（含两次噪声重复） | '+' | '.join(models)+' |','|---|---:|'+'---:|'*len(models)]
 for panel,label in labels.items():
  x=r['combined'][panel];lines.append('| '+label+' | '+str(x['n_repeated_observations'])+' | '+' | '.join(str(x['successes'][m]) for m in models)+' |')
 lines+=['','| 动词对 | 分母 | '+' | '.join(models)+' |','|---|---:|'+'---:|'*len(models)]
 for pair,x in r['motion_by_pair'].items():lines.append('| '+pair+' | '+str(x['n_repeated_observations'])+' | '+' | '.join(str(x['successes'][m]) for m in models)+' |')
lines+=['','## 读取结论','','- 主线瓶颈两训练种子的换手、抓→推和其余动作均高于匹配FM，同时保留换物体与原步骤下降。整任务是否守住，必须等最新s43配对E1。','- 双种子动作内有明显异质性：release→close的bn42为20/20、bn43为10/20，而raise→press是7/60与13/60；不能仅报动作合计。','- AUX9000的按→抬有局部收益，但相对纯FM瓶颈，物体、push、其余动作和原步骤均较低，不是整体更好的组合。','- 动作跟随使用冻结判据，包括位置/开闭等代理指标；不等于完整变体任务成功。','', '可复算入口：`read_a100.py`；本快照JSON保留逐比较完整统计、诊断、来源路径和SHA。没有修改原始数据、旧判据、训练或GPU队列。']
(HERE/'RESULTS_A100.md').write_text('\n'.join(lines)+'\n')
print(HERE/'RESULTS_A100.md')
