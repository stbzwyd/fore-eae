"""CPU-only exposure and existing outcome analysis; no causal overclaim."""
import json,collections,statistics
from pathlib import Path
from datetime import datetime,timezone
E=Path(__file__).resolve().parents[2];W=E/'validation/core_decline_repeats_20261112'
def read(p):return json.loads(Path(p).read_text())
packs={'small':'dev8_ep0_29_plus_motion_collection_v2_20261026T071319Z','expanded':'scale16_s2000000_20261104_plus_existing_push_v1'};exposure={};packstats={}
for label,name in packs.items():
 rows=read(E/'training/cf_demos'/name/'segments.json');counts=collections.defaultdict(collections.Counter)
 for r in rows:counts[r['task']][r['kind']]+=1
 exposure[label]={t:dict(c) for t,c in counts.items()};packstats[label]=dict(frames=sum(r['hi']-r['lo'] for r in rows),segments=len(rows),source=str(E/'training/cf_demos'/name/'segments.json'))
scale=read(E/'validation/scaleup50_x100_20261112/REPORT.json');tasks=[r['task'] for r in scale['per_task']['first20']]
def group(t):
 c=exposure['expanded'].get(t,{})
 return 'CF正例' if any(c.get(k,0)>0 for k in ('arm','object','motion')) else '包内仅原命令' if c else '未进入CF包'
groups={g:[t for t in tasks if group(t)==g] for g in ['CF正例','包内仅原命令','未进入CF包']}
lines=['# CF覆盖、下降任务复测与当前分析','',f'更新时间UTC：{datetime.now(timezone.utc).isoformat()}','',
'## 小数据与扩大数据到底指什么','',
'结构不变：两种瓶颈都是32个技能query＋32个状态query。小/扩大描述CF训练包，不描述网络大小。标准50任务示范在两者中都存在；采样比例都是标准75%、CF包25%。',
'旧包82,800帧、1,627段，来自8任务范围；扩大包342,866帧、6,997段，来自16任务范围。段包括原命令和替代命令，不能把全部帧/段都算成反事实正例。两组都是B0后1000+9000步，各自普通与瓶颈使用匹配配方。','',
'## 实际曝光分组（按segments.json的替代命令动作，不按目录名字）','',
'| 分组 | 任务数 | 任务 |','|---|---:|---|']
for g,ts in groups.items():lines.append(f"| {g} | {len(ts)} | {', '.join(ts)} |")
lines+=['','旧包8个任务中，7个有替代动作正例；click_alarmclock只有原命令分支。扩大包新增的place_container_plate也只有原命令分支。','',
'## 50任务逐任务CF段数','',
'每个单元为“换手 / 换物体 / 换动作”的动作段数；不是独立场景数，也不是训练抽样占比。','',
'| 任务 | 小包正例段 | 扩大包正例段 | 扩大曝光组 |','|---|---:|---:|---|']
for t in tasks:
 vals=[' / '.join(str(exposure[l].get(t,{}).get(k,0)) for k in ['arm','object','motion']) for l in packs]
 lines.append('| '+' | '.join([t,*vals,group(t)])+' |')
lines+=['','## 两轮复测安排','',
'交接积木、移动药瓶、移动订书机、积木大小排序；B0、扩大plain、扩大bn；固定core100场景和execute25，新增rep1/rep2推理噪声，共24项/2400次执行。不是新训练seed。原rep0结果保留。',
'所有模型在同任务同轮用相同噪声合同。完成后分别报rep0、rep1、rep2、跨轮均值与逐场翻转；场景重复不能当成300个独立场景。当前50×100和原core评测继续，不杀正在运行的工作。','',
'## 现在能说什么','',
'- handover原100场：B0 76、扩大plain 80、扩大bn 72。普通和瓶颈的数据一样，差8场不能归因于“只有瓶颈增加了CF”。这是该数据/配方下结构相关的差异；稳定性由两轮新噪声检查。',
'- handover确实有CF：小包47段换手、16段换动作；扩大包120段换手、57段换动作。数据变化可能与结构发生交互，但单凭一组分数不能确定是压缩丢空间细节、交接时序或偏好干扰。',
'- B0与扩大模型还相差额外训练步数、采样配方和优化器阶段；不能把B0→扩大模型的所有差值都叫“CF因果效果”。现有无CF对照用于辅助拆分。',
'- 不能用整任务成功率下降直接判断“不听指令”。这些任务还要求精确落点、姿态、释放和时限。','',
'## 成功判据对应的失败检查方向','',
'| 任务 | 官方判据关键条件 | 要区分的现象 |','|---|---|---|',
'| handover_block | 目标点xy各3cm、z1cm内，右夹爪打开 | 未完成交接 / 放置偏差 / 未释放 |',
'| move_pillbottle_pad | xy各3cm、目标高度5mm内，两夹爪打开 | 放错垫 / 高度或位置偏差 / 未释放 |',
'| move_stapler_pad | xyz各2cm/2cm/1cm、姿态条件、两夹爪打开 | 目标错 / 放置或姿态偏差 / 未释放 |',
'| blocks_ranking_size | 大小顺序、相邻间距x13cm/y3cm内、两夹爪打开 | 顺序错 / 不成行 / 间距错 / 未释放 |',
'',
'现有物理轨迹主要保存机器人关节与驱动目标，没有完整物体/目标终态；不能仅凭这些记录把失败定成上述某个具体原因。下面先报可直接验证的到时限比例与成功执行步数。','',
'| 任务 | 模型 | 完成场 | 失败 | 失败中耗尽动作预算 | 成功场动作步数中位数 |','|---|---|---:|---:|---:|---:|']
snapshot=read(E/'validation/all_task_tables_20261112/SNAPSHOT.json');stats=[]
for t in read(W/'MANIFEST.json')['task_hosts']:
 for model in ('B0','expanded_plain','expanded_bn'):
  rr=[]
  for item in snapshot['core_rows']:
   if item['task']==t and item['model']==model:rr.append(read(item['source']))
  failed=[r for r in rr if not r['success']];exhausted=sum(r['steps']>=r.get('step_limit',r.get('official_step_limit',10**8)) for r in failed)
  ss=[r['steps'] for r in rr if r['success']];med=statistics.median(ss) if ss else None
  stats.append(dict(task=t,model=model,n=len(rr),failures=len(failed),budget_exhausted=exhausted,success_steps_median=med))
  lines.append(f'| {t} | {model} | {len(rr)} | {len(failed)} | {exhausted} | {med if med is not None else "—"} |')
lines+=['','## 没有CF的任务如何体现','',
'1. 标准整任务按CF正例14任务、包内仅原命令2任务、未进入CF包34任务分组；每组同时列B0/plain/bn，展示原任务保持与跨任务影响。50任务宏平均仍完整报告。',
'2. “没教过也会听新命令”用CF-unseen E0和变体整任务回答；标准整任务上涨只说明执行变好，不直接证明新命令迁移。',
'3. 进一步按任务×命令类型标注曝光：某任务有换手数据，不等于它见过换动作。训练没有CF正例的任务仍见过正常示范，不叫完全未见任务。','',
'来源：训练包segments.json；validation/all_task_tables_20261112/SNAPSHOT.json；RoboTwin2/envs/四个任务的check_success；新复测MANIFEST和REPORT。']
(W/'CF_EXPOSURE_AND_FAILURES.json').write_text(json.dumps(dict(packstats=packstats,exposure=exposure,groups=groups,initial_failure_stats=stats),ensure_ascii=False,indent=2)+'\n')
(E/'docs/CF_EXPOSURE_AND_DECLINE_RECHECK_20261112.md').write_text('\n'.join(lines)+'\n');print('Groups:',{g:len(ts) for g,ts in groups.items()});print('Failure stats:',stats)
