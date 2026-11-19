"""Write the prespecified wrist supplement report from completed evaluation receipts."""
import argparse
import json
from pathlib import Path
import subprocess
import sys

HERE = Path(__file__).resolve().parent
PLOT_PYTHON = HERE.parents[5] / 'shared/envs/libero-a100/bin/python'
ARMS = ('sup_s42', 'ctrl_s42')


def read(path):
    return json.loads(path.read_text())


def plot(source, output):
    import matplotlib
    matplotlib.use('Agg')
    from matplotlib import pyplot as plt

    rows = [json.loads(line) for line in source.read_text().splitlines() if line]
    steps = [row['update'] for row in rows]
    values = [row['tanh_supp_alpha'] for row in rows]
    if steps != [1, *range(100, 3001, 100)]:
        raise ValueError(f'Incomplete final-arm gate history: {source}')
    fig, ax = plt.subplots(figsize=(7, 3.5), constrained_layout=True)
    ax.axhline(0, color='0.55', linewidth=.8)
    ax.plot([0, *steps], [0, *values], color='#1b6389', marker='.', linewidth=1.7)
    ax.set(xlabel='Optimizer update', ylabel='Gate coefficient  tanh(α)', xlim=(0, 3000))
    ax.grid(axis='y', alpha=.22)
    temp = output.with_suffix('.pending')
    fig.savefig(temp, format='png', dpi=170)
    plt.close(fig)
    temp.replace(output)


def cell_count(folder, arm, task, n, missing):
    path = folder / 'whole' / arm / task / 'SUMMARY.json'
    if not path.is_file():
        return missing
    row = read(path)
    if (row['status'] != 'COMPLETE' or row['model'] != arm or row['task'] != task
            or row['episodes'] != n or not 0 <= row['successes'] <= n):
        raise ValueError(f'Invalid whole-task completion record: {path}')
    return f"{row['successes']}/{n}"


def write(out):
    out = Path(out)
    contract = read(HERE / 'EVAL_CONTRACT.json')
    gates = {name: read(out / f'{name}.json') if (out / f'{name}.json').exists() else None
             for name in ('G1', 'G2', 'G3')}
    stopped = gates['G1'] is not None and gates['G1']['passed'] is False
    whole = contract['whole_task']
    cfg = contract['gates']
    n = whole['scenes_per_task']
    lines = ['# 腕部视觉补充通路评测', '',
             '| 任务 | 腕部补充 sup | 等步续训 ctrl | 历史扩大双路 | 历史扩大普通 |',
             '|---|---:|---:|---:|---:|']
    for task, info in whole['tasks'].items():
        missing = '未派工（G1 停止）' if stopped and task not in cfg['G1']['tasks'] else '待完成'
        results = [cell_count(out, arm, task, n, missing) for arm in ARMS]
        previous = info['historical_r0']
        lines.append(f"| {task} | {' | '.join(results)} | {previous['expanded_bn']}/{n} | {previous['expanded_plain']}/{n} |")
    lines += ['', '同一组冻结的 r0 场景，每次执行 50 个动作。两条新训练臂均使用最终 3000 步权重。',
              '', '| 判据 | 结果 | 实测 |', '|---|---|---|']
    for name, gate in gates.items():
        if gate is None:
            state = '未派工（G1 停止）' if stopped else '待完成'
            detail = '—'
        elif name == 'G3':
            state = {'PASS': '过', 'FAIL': '不过', 'INCOMPARABLE': '数据不可比',
                     'WAIT': '待完成'}[gate['status']]
            if gate['status'] in ('PASS', 'FAIL'):
                detail = (f"三项跟随均值，补充 {100*gate['macro']['sup_s42']:.1f}%，历史普通 "
                          f"{100*gate['macro']['expanded_plain']:.1f}%，差 {gate['delta_sup_minus_plain_pp']:+.1f} pp"
                          f"（要求 ≥ {cfg[name]['minimum_relative_to_plain_pp']} pp）")
            else:
                detail = f"待核对 {len(gate.get('audit_issues', gate.get('pending', [])))} 项"
        else:
            state = '过' if gate['passed'] else '不过'
            detail = (f"补充 {gate['a_successes']}/{gate['n']}，对照 {gate['b_successes']}/{gate['n']}，"
                      f"补充门槛 {cfg[name]['minimum_sup_successes']}/{gate['n']}")
            if name == 'G1':
                lo, hi = gate['ci95_pp']
                detail += (f"，要求补充高于对照；实测配对差 {gate['delta_pp']:+.1f} pp，"
                           f"分任务配对 bootstrap 95% CI [{lo:+.1f}, {hi:+.1f}] pp")
        lines.append(f'| {name} | {state} | {detail} |')
    training = HERE / 'runtime/sup_s42/PASSED.json'
    if training.is_file():
        source = Path(read(training)['attempt']) / 'ALPHA.jsonl'
        target = out / 'tanh_alpha.png'
        subprocess.run([str(PLOT_PYTHON), '-B', str(Path(__file__).resolve()),
                        '--plot', str(source), '--out', str(target)], check=True)
        rows = [json.loads(line) for line in source.read_text().splitlines() if line]
        k1000 = next(r['tanh_supp_alpha'] for r in rows if r['update'] == 1000)
        note = '，低于登记的绝对值 0.05' if abs(k1000) < .05 else ''
        lines += ['', '![正式训练期间的门控系数](tanh_alpha.png)', '',
                  f"第 1000 步 tanh(α) 为 {k1000:.4f}{note}，第 3000 步为 {rows[-1]['tanh_supp_alpha']:.4f}。"]
    if stopped:
        lines += ['', 'G1 未通过，评测在四个预登记任务完成后停止。']
    path = out / 'RESULTS.md'
    tmp = path.with_suffix('.pending')
    tmp.write_text('\n'.join(lines) + '\n', encoding='utf-8')
    tmp.replace(path)
    return path


if __name__ == '__main__':
    cli = argparse.ArgumentParser()
    cli.add_argument('--plot', type=Path)
    cli.add_argument('--out', type=Path, required=True)
    args = cli.parse_args()
    if args.plot:
        plot(args.plot, args.out)
    else:
        write(args.out)
