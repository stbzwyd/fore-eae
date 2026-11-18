"""Report standard LIBERO suites alongside the published openpi reference."""
import json
from pathlib import Path
import tempfile

SUITES = ('libero_spatial', 'libero_object', 'libero_goal', 'libero_10')
PUBLISHED = (98.8, 98.2, 98.0, 92.4, 96.85)
MODELS = {'bottleneck': '双路，A100-3', 'official': '官方 π0.5 LIBERO，A100-3'}
OUT = Path(__file__).resolve().parent / 'eval40x10'


def write(out=OUT):
    manifest = json.loads((out / 'scenes.json').read_text())
    totals = {}
    outcomes = {}
    renderers = set()
    rows = ['# LIBERO 任务成功率', '',
            '| 模型 | Spatial | Object | Goal | Long | 四套平均 | 本机已测 |',
            '|---|---:|---:|---:|---:|---:|---:|',
            '| π0.5 LIBERO，openpi 公布 | 98.8% | 98.2% | 98.0% | 92.4% | 96.85% | — |']
    for model, label in MODELS.items():
        suites = {name: [] for name in SUITES}
        outcomes[model] = {}
        for task_number, task in enumerate(manifest):
            suite, index = task['suite'], task['task_index']
            for ep, digest in enumerate(task['initial_state_sha256']):
                path = out / model / suite / str(index) / f'{ep}.json'
                if path.exists():
                    result = json.loads(path.read_text())
                    identity = result['suite'], result['task_index'], result['episode']
                    expected = suite, index, ep
                    if (identity != expected or result['task'] != task['task']
                            or result['initial_state_sha256'] != digest or result['model'] != model
                            or result['noise_seed'] != [7, task_number, ep] or result['reset_seed'] != 7
                            or type(result['success']) is not bool):
                        raise ValueError(f'Result incompatible with frozen panel: {path}')
                    renderers.add(result['renderer'])
                    if len(renderers) > 1:
                        raise ValueError(f'Mixed renderers in paired LIBERO run: {renderers}')
                    outcomes[model][identity] = result['success']
                    suites[suite].append(int(result['success']))
        hits = [sum(suites[s]) for s in SUITES]
        n = sum(map(len, suites.values()))
        cells = [f'{h}%' if len(suites[s]) == 100 else '—' for s, h in zip(SUITES, hits)]
        if n == 400:
            scores = (*hits, sum(hits) / 4)
            totals[model] = scores
            cells.append(f'{scores[-1]:.2f}%')
        else:
            cells.append('—')
        rows.append('| ' + ' | '.join([label, *cells, f'{n}/400']) + ' |')
    if 'bottleneck' in totals:
        local = totals['bottleneck']
        for label, ref in [('双路减 openpi 公布值', PUBLISHED), ('双路减同场官方权重', totals.get('official'))]:
            if ref is not None:
                cells = [f'{x-y:+.2f} pp' for x, y in zip(local, ref)]
                rows.append('| ' + ' | '.join([label, *cells, '—']) + ' |')
    if 'official' in totals and 'bottleneck' in totals:
        rows.extend(['', '## 同一初态与噪声下的逐场比较', '',
                     '| 套件 | 场数 | 两者成功 | 仅双路成功 | 仅官方成功 | 两者失败 |',
                     '|---|---:|---:|---:|---:|---:|'])
        paired = outcomes['bottleneck']
        official = outcomes['official']
        if paired.keys() != official.keys() or len(paired) != 400:
            raise ValueError('Paired comparison requires the same 400 episodes')
        for suite in (*SUITES, '合计'):
            keys = [key for key in paired if suite == '合计' or key[0] == suite]
            counts = [sum((paired[k], official[k]) == pair for k in keys)
                      for pair in ((True, True), (True, False), (False, True), (False, False))]
            rows.append('| ' + ' | '.join(str(x) for x in (suite, len(keys), *counts)) + ' |')
    rows.extend(['', '本机每套 10 个任务，每任务 10 个初态。两模型逐场共用初态和噪声。每套满 100 场显示成功率，四套满 400 场显示平均和差值。',
                 '', '公开参照采用 Physical Intelligence 发布的 LIBERO 微调 30k 权重成绩。其脚本默认每任务 50 场，四套共 2000 场；发布表未单列场数。[openpi 结果](https://github.com/Physical-Intelligence/openpi/tree/main/examples/libero#results) · [评测脚本](https://github.com/Physical-Intelligence/openpi/blob/main/examples/libero/main.py)',
                 '', 'LeRobot 的评测指南使用每任务 10 场；其公开的 π0.5 成绩来自额外微调 6000 步的权重。[LeRobot 评测说明](https://huggingface.co/docs/lerobot/libero#reproducing-published-results)', ''])
    with tempfile.NamedTemporaryFile('w', encoding='utf-8', dir=out, delete=False) as f:
        f.write('\n'.join(rows))
    Path(f.name).replace(out / 'RESULTS.md')


if __name__ == '__main__':
    write()
