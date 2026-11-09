"""Publish a fixed morning result snapshot; no experiment or metric changes."""
from pathlib import Path
import datetime
import json

E = Path(__file__).resolve().parents[2]
W = E / 'validation/results_20261109_1000'


def read(name):
    return json.loads((W / name).read_text())


def main():
    now = datetime.datetime.now(datetime.timezone.utc).isoformat()
    held = [read(f'HELD8_R{r}.json') for r in (0, 1) if (W / f'HELD8_R{r}.json').exists()]
    held = [d for d in held if len(d['tasks']) == 8]
    lines = [
        '# 2026-11-09 实验结果固定快照', '', f'生成UTC：{now}。', '',
        '扩大 plain 已在北京时间11-09 02:18完成S1 1000＋主段9000步，03:49完成参数与assets回传。扩大两臂同seed42、batch64、75%标准/25%CF、342866帧CF；9000为主段标签，累计10000步。', '',
        '## 扩大同数据、同步数：CF-unseen 8任务', '',
        '这些任务在基础训练中见过正常示范，但没有用于本轮CF训练。每轮160场；两轮是采样噪声重复，不是两个训练seed。只使用完整8任务快照。', '',
        '|面板|分母/轮|扩大plain r0/r1|扩大瓶颈 r0/r1|',
        '|---|---:|---:|---:|',
    ]
    for label, key in [('换手', 'arm'), ('换物体结束状态', 'object_endpoint'), ('抓→推', 'grasp_push'), ('其余motion', 'remaining_motion'), ('全部motion', 'all_motion'), ('原步骤', 'step')]:
        rows = [d['panels'][key] for d in held]
        vals = lambda name: '/'.join(str(v['successes'][name]) for v in rows)
        lines.append(f"|{label}|{rows[0]['n']}|{vals('expanded_plain')}|{vals('expanded_bn')}|")
    if len(held) < 2:
        lines += ['', 'r1原始8任务已完成；本快照中r1完整统计仍在汇总，不把旧7任务分母混进表。']
    for r in (0, 1):
        p = W / f'EXPANDED_DIRECT_R{r}.json'
        if p.exists():
            d = json.loads(p.read_text())
            lines += ['', f'### r{r} 瓶颈减plain的直接配对差值', '', '|面板|差值pp|场景bootstrap 95%CI pp|赢/输|双侧sign p|', '|---|---:|---:|---:|---:|']
            for key, v in d['panels'].items():
                name = 'expanded_bn'
                ci = v['delta_ci95'][name]
                win, lose = v['wins_losses'][name]
                lines.append(f"|{key}|{100*v['delta_vs_first'][name]:+.2f}|[{100*ci[0]:+.2f}, {100*ci[1]:+.2f}]|{win}/{lose}|{v['sign_p'][name]:.4g}|")
    lines += [
        '', '扩大数据后，普通结构也达到换手满分；瓶颈换物体略高，plain抓→推更高。现有完整读数不能支持“瓶颈在所有跟随面板上优于同数据plain”。后续先完成已经排好的原任务保持与连续变体比较，不换方向、不开新seed。', '',
        '## 标准整任务core160：完整结果', '',
        '|模型|成功/160|', '|---|---:|', '|P4000|98|', '|小瓶颈4000|91|', '|P9000|105|', '|小瓶颈9000|124|', '|扩大瓶颈|122|', '|扩大plain|正在评测，未完成|', '',
        '更正昨晚共同100场的部分判断：完整160场中P续训也提高了7场；瓶颈提高33场。同旧数据、同9000主段预算下，瓶颈比P高19/160＝11.875pp；配对31赢12输，场景bootstrap CI [+4.36,+20.00]pp。这是seed42结果，评测场景CI不代表训练seed稳定性。扩大plain的core E1已在A100-2启动；没有完成之前不把122与105的差值归因于结构。', '',
        '## 小数据同步数：held8完整两轮', '',
        '|面板|分母/轮|P9000 r0/r1|瓶颈9000 r0/r1|', '|---|---:|---:|---:|',
    ]
    small = [read(f'P9000_BN9000_HELD8_R{r}.json') for r in (0, 1)]
    for label, key in [('换手', 'arm'), ('换物体', 'object_endpoint'), ('抓→推', 'grasp_push'), ('其余motion', 'remaining_motion'), ('原步骤', 'step')]:
        rows = [d['panels'][key] for d in small]
        vals = lambda name: '/'.join(str(v['successes'][name]) for v in rows)
        lines.append(f"|{label}|{rows[0]['n']}|{vals('P9000')}|{vals('bn9000')}|")
    lines += ['', '小数据瓶颈push更高、换手更低，原步骤接近。续训并非全面提高：P的push由85/85降到53/60，瓶颈由105/110降到89/86（/220）。', '',
              '## 连续换手变体：完整6任务', '', '每模型原手120场、换手120场；联合成功必须任务完成且关键动作用指定手。', '',
              '|模型|换手任务完成|换手指定手|换手联合成功|原手联合成功|', '|---|---:|---:|---:|---:|',
              '|ctrl42|100|0|0|102|', '|P4000|20|37|15|91|', '|瓶颈4000|30|41|22|78|']
    for name, d in read('VARIANT_NEW_MODELS_FULL6.json').items():
        s = d['counts']['swap']; o = d['counts']['standard']
        lines.append(f"|{name}|{s['task_completed']}|{s['requested_arm']}|{s['both']}|{o['both']}|")
    lines += ['|专家流程参考|39|43|39|119|', '',
              '扩大瓶颈换手联合成功27/120，但扩大plain尚待比较，不能排除数据效应。小瓶颈续训后联合成功22→15；标准整任务提高并没有转成连续换手提高。专家39是既定流程表现，不是物理绝对上限。bell/bn9000全部40场已完成，原失败来自服务清理超时；保留失败日志，只恢复完成收据，未重跑轨迹。', '',
              '## 空指令、hard与旧dev', '',
              '|H20-1同批模型|原指令/80|空指令/80|', '|---|---:|---:|', '|ctrl42|53|50|', '|P4000|49|29|', '|瓶颈4000|48|29|', '',
              'A100-1另一批：ctrl42为50→54，P9000为55→31；bn9000和扩大两臂仍在跑/排队。普通P也明显依赖语言，不能将空指令下降单独归给瓶颈。机器批次分别保留，不混加成功数。', '',
              'hard三任务60场：原B0 17；P9000 8；小瓶颈9000 7；扩大瓶颈12。扩大后有恢复，但仍未超过B0；扩大plain已排入同一冻结hard协议。', '',
              '|旧dev面板|分母/轮|P9000 r0/r1|瓶颈9000 r0/r1|', '|---|---:|---:|---:|']
    dev = [read(f'CORE_E0_R{r}.json') for r in (0, 1)]
    for label, key in [('换手','arm'),('换物体','object_endpoint'),('抓→推','grasp_push'),('其余motion','remaining_motion'),('原步骤','step')]:
        rows=[d['panels'][key]for d in dev]
        vals=lambda name:'/'.join(str(v['successes'][name])for v in rows)
        lines.append(f"|{label}|{rows[0]['n']}|{vals('P9000')}|{vals('bn9000')}|")
    lines += ['', '## 已继续执行', '',
              '- 扩大plain的core160 E1、hard3、旧dev两轮、连续换手6任务、原/空指令共14项已注册；core E1先于新低优先作业领取空卡，已实际开跑。',
              '- 扩大两臂的全局最终checkpoint收据已补齐，50任务扩大评测不再假等模型；现处场景生成阶段。官方π0.5初始化训练仍按原依赖等待扩大评测，没有擅自跳过。',
              '- S权重旧传输三次rsync断流均保留，现通过既有TAR回退和逐文件SHA重传，完成自动接H20-2原/空指令；这项当前没有行为结果。',
              '- CPU队列检查PASS：84项、冻结场景/批次/恢复协议保持；没有更改训练配方、动作判据或冻结文件。', '',
              '完整原始统计、配对区间、技术恢复、未完成状态均在本目录JSON；结果总账只追加。']
    (W / 'REPORT.md').write_text('\n'.join(lines) + '\n')
    print(W / 'REPORT.md')


if __name__ == '__main__':
    main()
