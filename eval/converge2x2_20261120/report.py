"""Incremental and terminal reporting for the 2026-11-20 2x2 convergence closure queue.

Generates and updates:
1. validation/converge2x2_20261120/NOCF_FULL50_REPORT.json & NOCF_FULL50_RESULTS.md
   (5-model 2x2 whole-task benchmark: B0, nocf_plain, nocf_bn, expanded_plain, expanded_bn)
2. validation/converge2x2_20261120/HELD8_CONVERGE_REPORT.json & HELD8_CONVERGE_RESULTS.md
   (held8 r0 step following across B0 + 2x2 + sup_s42 + ctrl_s42, plus G3 gate receipt)
3. validation/converge2x2_20261120/TASKCMD_REPLAN_REPORT.json & TASKCMD_REPLAN_RESULTS.md
   (semantic_step_gate taskcmd vs taskcmd_replan vs goalstep across 4 drop tasks x 2 models)
"""
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import functools
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import random
from statistics import mean
import sys

HERE = Path(__file__).resolve().parent
E = HERE.parents[1]
OUT = E / 'validation/converge2x2_20261120'
LOG = E.parents[2] / 'log'
SCALEUP50 = E / 'validation/scaleup50_x100_20261112'
BASE50 = E.parent / '20261019_pi05_control_confirmation/evaluation/checkpoint030000_all50_100'
WRIST_DIR = E / 'training/supplement_20261119'
CLOSED_VAL = E / 'validation/closed_loop_20261110'
SEMANTIC_DIR = E / 'eval/semantic_step_gate_20261118'
SEMANTIC_OUT = E / 'validation/semantic_step_gate_20261118'

sys.path.insert(0, str(HERE))
import cell as cell_mod
sys.path.insert(0, str(E / 'eval'))
import eae_launch


def read_opt(path):
    p = Path(path)
    return json.loads(p.read_bytes()) if p.is_file() else {}


def load(path):
    return json.loads(Path(path).read_bytes())


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def now_utc():
    return datetime.now(timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ')


@functools.lru_cache(maxsize=4096)
def empirical_sum_dist(counts_tuple):
    """Exact empirical bootstrap distribution of a task's sum of integer per-scene values."""
    # counts_tuple: tuple of (val, count) pairs summing to n
    n = sum(c for _, c in counts_tuple)
    probs = [(v, c / n) for v, c in counts_tuple if c > 0]
    dist = {0: 1.0}
    for _ in range(n):
        nxt = {}
        for s, p in dist.items():
            for dv, w in probs:
                nxt[s + dv] = nxt.get(s + dv, 0.0) + p * w
        dist = nxt
    items = sorted(dist.items())
    return tuple(k for k, _ in items), tuple(v for _, v in items)


def bootstrap_ci_pp(diff_map, seed=20261120, reps=5000):
    if not diff_map:
        return None
    tasks = sorted({t for t, _ in diff_map})
    totals = [0] * reps
    rng = random.Random(seed)
    for task in tasks:
        vals = [v for (t, _), v in diff_map.items() if t == task]
        unique = sorted(set(vals))
        counts = tuple((u, vals.count(u)) for u in unique)
        outcomes, weights = empirical_sum_dist(counts)
        draws = rng.choices(outcomes, weights=weights, k=reps)
        totals = [a + b for a, b in zip(totals, draws)]
    totals.sort()
    n = len(diff_map)
    return [round(100.0 * totals[int(0.025 * reps)] / n, 4), round(100.0 * totals[int(0.975 * reps) - 1] / n, 4)]


def paired_contrast(a_map, b_map, keys):
    common = sorted(set(keys) & set(a_map) & set(b_map))
    if not common:
        return dict(n=0)
    diffs = {}
    for k in common:
        if (a_map[k]['seed'], a_map[k]['language']) != (b_map[k]['seed'], b_map[k]['language']):
            raise ValueError(f'Scene mismatch at {k}')
        diffs[k] = int(bool(a_map[k]['success'])) - int(bool(b_map[k]['success']))
    return dict(
        n=len(common),
        a_successes=sum(int(bool(a_map[k]['success'])) for k in common),
        b_successes=sum(int(bool(b_map[k]['success'])) for k in common),
        wins=sum(v == 1 for v in diffs.values()),
        losses=sum(v == -1 for v in diffs.values()),
        ties=sum(v == 0 for v in diffs.values()),
        delta_pp=round(100.0 * sum(diffs.values()) / len(common), 4),
        ci95_pp=bootstrap_ci_pp(diffs),
    )


def interaction_2x2(exp_bn, exp_pl, nocf_bn, nocf_pl, keys):
    common = sorted(set(keys) & set(exp_bn) & set(exp_pl) & set(nocf_bn) & set(nocf_pl))
    if not common:
        return dict(n=0)
    diffs = {}
    for k in common:
        s0 = (exp_bn[k]['seed'], exp_bn[k]['language'])
        for m in (exp_pl, nocf_bn, nocf_pl):
            if (m[k]['seed'], m[k]['language']) != s0:
                raise ValueError(f'2x2 scene mismatch at {k}')
        d_cf = int(bool(exp_bn[k]['success'])) - int(bool(exp_pl[k]['success']))
        d_nocf = int(bool(nocf_bn[k]['success'])) - int(bool(nocf_pl[k]['success']))
        diffs[k] = d_cf - d_nocf
    return dict(
        n=len(common),
        sum_diff=sum(diffs.values()),
        delta_pp=round(100.0 * sum(diffs.values()) / len(common), 4),
        ci95_pp=bootstrap_ci_pp(diffs),
        formula='(expanded_bn - expanded_plain) - (nocf_bn - nocf_plain)',
    )


def load_historical_50x100():
    contract = load(BASE50 / 'official_eval_contract.json')
    tasks = contract['terminal_tasks']
    data = {'B0': {}, 'expanded_plain': {}, 'expanded_bn': {}}
    b0_sum = load(BASE50 / 'summary.json')
    for row in b0_sum['rows']:
        key = (row['task'], int(row['episode']))
        scene = contract['panels'][row['task']]['scenes'][int(row['episode'])]
        data['B0'][key] = dict(seed=row['seed'], language=scene['language'], success=bool(row['success']))
    s50_manifest = load(SCALEUP50 / 'MANIFEST.json')
    for job in s50_manifest['jobs']:
        desc = load(SCALEUP50 / 'descriptors' / f"{job['name']}.json")
        s = load(Path(desc['out']) / 'summary.json')
        for row in s['rows']:
            key = (row['task'], int(row['episode']))
            data[job['model']][key] = dict(seed=row['seed'], language=row['language'], success=bool(row['success']))
    return contract, tasks, data


def build_nocf50_report(manifest):
    contract, tasks, data = load_historical_50x100()
    data['nocf_plain'] = {}
    data['nocf_bn'] = {}
    for c in manifest['cells']:
        if c['kind'] != 'nocf50':
            continue
        model = c['short_model']
        task = c['task']
        ep_root = Path(c['out']) / 'episodes' / task
        for p in sorted(ep_root.glob('episode*/result.json')):
            r = read_opt(p)
            if r.get('complete') is True:
                key = (task, int(r['episode']))
                data[model][key] = dict(seed=r['seed'], language=r['language'], success=bool(r['success']))

    groups = dict(load(SCALEUP50 / 'GROUPS.json'))
    groups['all50'] = tasks
    groups['bigdiff12'] = manifest['bigdiff12_tasks']
    models5 = ('B0', 'nocf_plain', 'nocf_bn', 'expanded_plain', 'expanded_bn')

    per_task = []
    for task in tasks:
        keys = {(task, ep) for ep in range(100)}
        row = dict(
            task=task,
            expected=100,
            in_bigdiff12=task in set(manifest['bigdiff12_tasks']),
            models={
                m: dict(
                    completed=sum(1 for k in keys if k in data[m]),
                    successes=sum(int(data[m][k]['success']) for k in keys if k in data[m]),
                )
                for m in models5
            },
            nocf_bn_minus_nocf_plain=paired_contrast(data['nocf_bn'], data['nocf_plain'], keys),
            expanded_bn_minus_expanded_plain=paired_contrast(data['expanded_bn'], data['expanded_plain'], keys),
            interaction_2x2=interaction_2x2(
                data['expanded_bn'], data['expanded_plain'], data['nocf_bn'], data['nocf_plain'], keys
            ),
        )
        per_task.append(row)

    group_order = ('all50', 'core8', 'additional_cf8', 'no_cf34', 'bell_clock', 'bigdiff12')
    comparisons = {}
    for gname in group_order:
        subset = groups[gname]
        keys = {(t, ep) for t in subset for ep in range(100)}
        comparisons[gname] = dict(
            tasks=len(subset),
            expected=len(keys),
            models={
                m: dict(
                    completed=sum(1 for k in keys if k in data[m]),
                    successes=sum(int(data[m][k]['success']) for k in keys if k in data[m]),
                )
                for m in models5
            },
            nocf_bn_minus_nocf_plain=paired_contrast(data['nocf_bn'], data['nocf_plain'], keys),
            expanded_bn_minus_expanded_plain=paired_contrast(data['expanded_bn'], data['expanded_plain'], keys),
            interaction_2x2=interaction_2x2(
                data['expanded_bn'], data['expanded_plain'], data['nocf_bn'], data['nocf_plain'], keys
            ),
            nocf_plain_minus_B0=paired_contrast(data['nocf_plain'], data['B0'], keys),
            nocf_bn_minus_B0=paired_contrast(data['nocf_bn'], data['B0'], keys),
            expanded_plain_minus_nocf_plain=paired_contrast(data['expanded_plain'], data['nocf_plain'], keys),
            expanded_bn_minus_nocf_bn=paired_contrast(data['expanded_bn'], data['nocf_bn'], keys),
        )

    complete = len(data['nocf_plain']) == 5000 and len(data['nocf_bn']) == 5000
    nocf_cells_done = sum(1 for c in manifest['cells'] if c['kind'] == 'nocf50' and cell_mod.cell_progress(c)[0])
    report = dict(
        utc=now_utc(),
        status='COMPLETE' if complete else 'RUNNING_OR_QUEUED',
        complete=complete,
        marker='claude-nocf-full50-go-20261120',
        expected_per_model=5000,
        cells_complete=nocf_cells_done,
        cells_total=100,
        checkpoints=dict(
            B0=str(E.parent / '20261019_pi05_control_confirmation/checkpoints/pi05_aloha_full_base/20261019_pi05_control_confirmation/30000'),
            nocf_plain=manifest['nocf_models']['nocf_plain']['checkpoint'],
            nocf_bn=manifest['nocf_models']['nocf_bn']['checkpoint'],
            expanded_plain=str(E / 'checkpoints/pi05_aloha_full_base/scaleup_20261104_plain_s42/9000'),
            expanded_bn=str(E / 'checkpoints/pi05_aloha_full_base/scaleup_20261104_bottleneck_s42/9000'),
        ),
        completed={m: len(data[m]) for m in models5},
        successes_on_own_completed={m: sum(int(r['success']) for r in data[m].values()) for m in models5},
        groups=groups,
        comparisons={'complete100': comparisons},
        per_task={'complete100': per_task},
    )
    eae_launch.atomic(OUT / 'NOCF_FULL50_REPORT.json', report)

    def fmt_ci(pair_obj):
        if not pair_obj or not pair_obj.get('n'):
            return '待完成'
        ci = pair_obj['ci95_pp']
        return f"{pair_obj['delta_pp']:+.2f}pp [{ci[0]:+.2f}, {ci[1]:+.2f}] (n={pair_obj['n']})"

    def fmt_cell(m_obj, exp):
        if m_obj['completed'] == 0:
            return f"0/{exp} (待测)"
        pct = 100.0 * m_obj['successes'] / m_obj['completed']
        suffix = '' if m_obj['completed'] == exp else f' [已完成 {m_obj["completed"]}/{exp}]'
        return f"{m_obj['successes']}/{m_obj['completed']} ({pct:.1f}%){suffix}"

    lines = [
        '# `nocf` 50×100 全基准与 `B0 + 2×2` 主表报告',
        '',
        f'- 更新时间（UTC）：`{report["utc"]}`',
        f'- 状态：**`{report["status"]}`**（`nocf` 完成任务单元：`{nocf_cells_done}/100`，`nocf_plain` `{len(data["nocf_plain"])}/5000` 场，`nocf_bn` `{len(data["nocf_bn"])}/5000` 场）',
        f'- 登记标记：`claude-nocf-full50-go-20261120`',
        f'- 协议：`clean`, `execute_steps = 50`, `denoise_steps = 10`, `replicate = 0`, 冻结契约 `{cell_mod.CONTRACT50_SHA[:16]}...`',
        '',
        '## 1. 核实 Checkpoint 路径',
        '',
        f'- `nocf_plain` (`nocf_20261110_plain_s42`)：`{manifest["nocf_models"]["nocf_plain"]["checkpoint"]}`',
        f'- `nocf_bn` (`nocf_20261110_bn_s42`)：`{manifest["nocf_models"]["nocf_bn"]["checkpoint"]}`',
        f'- 历史同契约配对基线：`B0` (`30000`)、`expanded_plain` (`scaleup_20261104_plain_s42/9000`)、`expanded_bn` (`scaleup_20261104_bottleneck_s42/9000`)',
        '',
        '## 2. `B0 + 2×2` 分组主表（`complete100`）',
        '',
        '| 任务组 | 期望场数 | `B0` | `nocf_plain` | `nocf_bn` | `expanded_plain` | `expanded_bn` | `nocf (bn - plain)` | `CF (bn - plain)` | `2×2` 交互项 |',
        '|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|',
    ]
    for gname in group_order:
        g = comparisons[gname]
        exp = g['expected']
        lines.append(
            f"| `{gname}` | {exp} | {fmt_cell(g['models']['B0'], exp)} | {fmt_cell(g['models']['nocf_plain'], exp)} "
            f"| {fmt_cell(g['models']['nocf_bn'], exp)} | {fmt_cell(g['models']['expanded_plain'], exp)} "
            f"| {fmt_cell(g['models']['expanded_bn'], exp)} | {fmt_ci(g['nocf_bn_minus_nocf_plain'])} "
            f"| {fmt_ci(g['expanded_bn_minus_expanded_plain'])} | {fmt_ci(g['interaction_2x2'])} |"
        )

    lines += [
        '',
        '## 3. `no_cf34` 退化来源拆解（继续步数 vs. CF 混训 vs. 接口瓶颈）',
        '',
        f"- `nocf_plain - B0`（纯 `+10k` 普通继续微调效应）：`{fmt_ci(comparisons['no_cf34']['nocf_plain_minus_B0'])}`",
        f"- `expanded_plain - nocf_plain`（同 `40k` 步下 25% 16 任务 CF 混入效应）：`{fmt_ci(comparisons['no_cf34']['expanded_plain_minus_nocf_plain'])}`",
        f"- `nocf_bn - nocf_plain`（无 CF 时纯 32+32 接口瓶颈效应）：`{fmt_ci(comparisons['no_cf34']['nocf_bn_minus_nocf_plain'])}`",
        f"- `expanded_bn - expanded_plain`（有 CF 时 32+32 接口瓶颈效应）：`{fmt_ci(comparisons['no_cf34']['expanded_bn_minus_expanded_plain'])}`",
        '',
        '## 4. 12 个显著差异任务逐任务对照（含 2×2 交互项）',
        '',
        '| 任务 | `B0` | `nocf_plain` | `nocf_bn` | `expanded_plain` | `expanded_bn` | `nocf (bn-plain)` | `CF (bn-plain)` | `2×2` 交互项 |',
        '|---|---:|---:|---:|---:|---:|---:|---:|---:|',
    ]
    by_task = {r['task']: r for r in per_task}
    for task in manifest['bigdiff12_tasks']:
        r = by_task[task]
        m = r['models']
        lines.append(
            f"| `{task}` | {m['B0']['successes']}/100 | {m['nocf_plain']['successes']}/{m['nocf_plain']['completed']} "
            f"| {m['nocf_bn']['successes']}/{m['nocf_bn']['completed']} | {m['expanded_plain']['successes']}/100 "
            f"| {m['expanded_bn']['successes']}/100 | {fmt_ci(r['nocf_bn_minus_nocf_plain'])} "
            f"| {fmt_ci(r['expanded_bn_minus_expanded_plain'])} | {fmt_ci(r['interaction_2x2'])} |"
        )
    lines += [
        '',
        '## 5. 全部 50 任务完成进度与计数',
        '',
        '| 任务 | 组别 | `B0` | `nocf_plain` | `nocf_bn` | `expanded_plain` | `expanded_bn` |',
        '|---|---|---:|---:|---:|---:|---:|',
    ]
    core_set, add_set = set(groups['core8']), set(groups['additional_cf8'])
    for r in per_task:
        t = r['task']
        grp = 'core8' if t in core_set else ('additional_cf8' if t in add_set else 'no_cf34')
        m = r['models']
        lines.append(
            f"| `{t}` | `{grp}` | {m['B0']['successes']}/100 | {m['nocf_plain']['successes']}/{m['nocf_plain']['completed']} "
            f"| {m['nocf_bn']['successes']}/{m['nocf_bn']['completed']} | {m['expanded_plain']['successes']}/100 "
            f"| {m['expanded_bn']['successes']}/100 |"
        )
    md = '\n'.join(lines) + '\n'
    (OUT / 'NOCF_FULL50_RESULTS.md').write_text(md)
    (LOG / 'NOCF_FULL50_RESULTS.md').write_text(md)
    return report


def score_single_held8_model(paths_by_task, tasks, full_ref):
    import cf_expert_report
    import e0_v11
    p90 = {t: entry['p90'] for t, entry in full_ref['calibration']['tasks'].items()}
    excluded = {tuple(k) for k in full_ref['excluded_keys']}
    unseen_root = E / 'validation/unseen_e0_20261106'

    def load_one(task):
        expert = {}
        for p in sorted((unseen_root / 'feasibility' / task).glob('*/episode*/result.json')):
            ep = load(p)
            for row in ep.get('rows', []):
                if row['kind'] in ('arm', 'object'):
                    expert[(ep['task'], ep['episode'], row['step'], row['caption'])] = cf_expert_report.outcome(row)
        rows, diag = e0_v11.load(str(paths_by_task[task]), expert, p90)
        return rows, diag

    merged = {}
    with ThreadPoolExecutor(8) as pool:
        for rows, diag in pool.map(load_one, tasks):
            if diag['missing_npz'] or diag['empty_traces']:
                raise ValueError(f'Incomplete trace in held8 scoring: {diag}')
            merged.update(rows)

    kept = [k for k in sorted(merged) if k not in excluded]
    counts = dict(
        arm=sum(int(bool(merged[k]['arm'])) for k in kept if k[3] == 'arm' and merged[k]['expert'] == 'followed'),
        object_endpoint=sum(
            int(bool(merged[k]['end']['nearer']))
            for k in kept
            if k[3] == 'object' and merged[k]['expert'] == 'followed' and merged[k]['end'] and merged[k]['end'].get('nearer') is not None
        ),
        grasp_push=sum(
            int(bool(merged[k]['motion_follow']))
            for k in kept
            if k[3] == 'motion' and merged[k]['motion_pair'] == 'grasp->push' and merged[k]['motion_follow'] is not None
        ),
        other_motion=sum(
            int(bool(merged[k]['motion_follow']))
            for k in kept
            if k[3] == 'motion' and merged[k]['motion_pair'] != 'grasp->push' and merged[k]['motion_follow'] is not None
        ),
        original_step=sum(int(bool(merged[k]['success'])) for k in kept if k[3] == 'step'),
    )
    return counts


def build_held8_report(manifest):
    cells = [c for c in manifest['cells'] if c['kind'] == 'held8']
    by_model = {'nocf_bn': [], 'sup_s42': [], 'ctrl_s42': []}
    for c in cells:
        done, n = cell_mod.cell_progress(c)
        by_model[c['short_model']].append(dict(task=c['task'], complete=done, completed=n, expected=20, out=c['out']))

    prior = load(CLOSED_VAL / 'NOCF_PLAIN_HELD8_E0_R0_SCORED_20261120.json')
    wrist_cfg = load(WRIST_DIR / 'EVAL_CONTRACT.json')['held8']
    full_ref = load(Path(wrist_cfg['reference']).with_name('FULL_E0.json'))
    tasks = manifest['held8_tasks']

    table = {
        'arm': dict(n=73, successes=dict(prior['arm_expert_followed']['successes'])),
        'object_endpoint': dict(n=78, successes=dict(prior['object_endpoint_nearer']['successes'])),
        'grasp_push': dict(n=220, successes=dict(prior['grasp_push_follow']['successes'])),
        'other_motion': dict(n=80, successes=dict(prior['other_motion_follow']['successes'])),
        'original_step': dict(n=820, successes=dict(prior['original_step']['successes'])),
    }

    scored_models = []
    for short_m in ('nocf_bn', 'sup_s42', 'ctrl_s42'):
        if all(x['complete'] for x in by_model[short_m]):
            paths = {x['task']: x['out'] for x in by_model[short_m]}
            counts = score_single_held8_model(paths, tasks, full_ref)
            for k, v in counts.items():
                table[k]['successes'][short_m] = v
            scored_models.append(short_m)

    g3_receipt = None
    if all(x['complete'] for m in ('sup_s42', 'ctrl_s42') for x in by_model[m]):
        sys.path.insert(0, str(WRIST_DIR))
        import G3
        g3_receipt = G3.score(WRIST_DIR / 'evaluation/held8')
        eae_launch.atomic(WRIST_DIR / 'evaluation/G3.json', g3_receipt)

    done_cells = sum(1 for c in cells if cell_mod.cell_progress(c)[0])
    report = dict(
        utc=now_utc(),
        status='COMPLETE' if done_cells == 24 else 'RUNNING_OR_QUEUED',
        complete=done_cells == 24,
        markers=['claude-converge-2x2-20261120'],
        cells_complete=done_cells,
        cells_total=24,
        scored_new_models=scored_models,
        progress_by_model={
            m: dict(
                cells_complete=sum(1 for x in rows if x['complete']),
                episodes_complete=sum(x['completed'] for x in rows),
                episodes_expected=160,
                tasks=rows,
            )
            for m, rows in by_model.items()
        },
        panels=table,
        g3_gate=g3_receipt,
    )
    eae_launch.atomic(OUT / 'HELD8_CONVERGE_REPORT.json', report)

    models_order = ('B0', 'nocf_plain', 'nocf_bn', 'expanded_plain', 'expanded_bn', 'sup_s42', 'ctrl_s42')
    def cell_str(panel_key, m):
        n = table[panel_key]['n']
        val = table[panel_key]['successes'].get(m)
        if val is None:
            p = report['progress_by_model'][m]
            return f"待完成 ({p['episodes_complete']}/160)"
        return f"{val}/{n} ({100.0 * val / n:.1f}%)"

    lines = [
        '# `held8` 跨任务局部改步（`E0, r0`）主表收口与手腕旁路 `G3` 报告',
        '',
        f'- 更新时间（UTC）：`{report["utc"]}`',
        f'- 状态：**`{report["status"]}`**（已完成单元：`{done_cells}/24`）',
        '- 协议：冻结 `unseen_e0_20261106` `held8` 8 任务 × 20 场（`r0`, `execute=25`），使用冻结 `b0_grasp_p90.json` 阈值与相同非平凡样本集。',
        '',
        '## 1. 统一口径 `held8 E0 (r0)` 逐步跟随对照表',
        '',
        '| 模型 | 换手跟随 (`/73`) | 换目标近终点 (`/78`) | 抓改推跟随 (`/220`) | 其它动作词 (`/80`) | 原步骤保持 (`/820`) |',
        '|---|---:|---:|---:|---:|---:|',
    ]
    for m in models_order:
        lines.append(
            f"| `{m}` | {cell_str('arm', m)} | {cell_str('object_endpoint', m)} "
            f"| {cell_str('grasp_push', m)} | {cell_str('other_motion', m)} | {cell_str('original_step', m)} |"
        )
    if g3_receipt:
        lines += [
            '',
            '## 2. 手腕旁路预注册 `G3` 门控结果',
            '',
            f"- `G3` 状态：**`{g3_receipt.get('status')}`**",
            f"- 三面板宏平均：`expanded_plain = {100*g3_receipt['macro']['expanded_plain']:.2f}%`，`sup_s42 = {100*g3_receipt['macro']['sup_s42']:.2f}%`，`ctrl_s42 = {100*g3_receipt['macro']['ctrl_s42']:.2f}%`",
            f"- `sup_s42 - expanded_plain`：`{g3_receipt['delta_sup_minus_plain_pp']:+.2f}pp`（门控阈值 `>= {g3_receipt['minimum_delta_pp']:+.1f}pp`）",
        ]
    md = '\n'.join(lines) + '\n'
    (OUT / 'HELD8_CONVERGE_RESULTS.md').write_text(md)
    (LOG / 'HELD8_CONVERGE_RESULTS.md').write_text(md)
    return report


def build_replan_report(manifest):
    sys.path.insert(0, str(SEMANTIC_DIR))
    from suite import PANEL, completed, directory, scenes, taskcmd_reference

    def paired_diff(rows_a, rows_b):
        common = sorted(set(rows_a) & set(rows_b))
        if not common:
            return dict(n=0, delta_pp=None, ci95_pp=None)
        diffs = [int(bool(rows_a[e]['success'])) - int(bool(rows_b[e]['success'])) for e in common]
        rng = random.Random(20261120)
        n = len(diffs)
        if len(set(diffs)) == 1:
            ci = [round(100.0 * diffs[0], 4)] * 2
        else:
            samples = sorted(100.0 * sum(rng.choices(diffs, k=n)) / n for _ in range(5000))
            ci = [round(samples[125], 4), round(samples[4874], 4)]
        return dict(
            n=n,
            a_successes=sum(int(bool(rows_a[e]['success'])) for e in common),
            b_successes=sum(int(bool(rows_b[e]['success'])) for e in common),
            delta_pp=round(100.0 * mean(diffs), 4),
            ci95_pp=ci,
        )

    replan_cells = [c for c in manifest['cells'] if c['kind'] == 'replan']
    done_cells = sum(1 for c in replan_cells if cell_mod.cell_progress(c)[0])
    rows_out = []
    pooled = {m: {'taskcmd': {}, 'taskcmd_replan': {}, 'goalstep': {}} for m in cell_mod.REPLAN_MODELS}

    for task in cell_mod.REPLAN_TASKS:
        expected = {s['episode']: s for s in scenes('taskcmd', task)}
        for model in cell_mod.REPLAN_MODELS:
            tc_old = taskcmd_reference(model, task)
            tc_new = completed(directory('taskcmd', model, task), task)
            if tc_old.keys() & tc_new.keys():
                raise ValueError(f'Duplicate taskcmd episodes in {model}/{task}')
            tc = tc_old | tc_new
            gs = completed(directory('goalstep', model, task), task)
            rp = completed(directory('taskcmd_replan', model, task), task)
            for ep, r in rp.items():
                if (r['seed'], r['condition'], r['checkpoint']) != (
                    expected[ep]['seed'], 'taskcmd_replan', PANEL['models'][model]['checkpoint']
                ):
                    raise ValueError(f'Identity mismatch in taskcmd_replan {model}/{task}/{ep}')
            for k, src in (('taskcmd', tc), ('taskcmd_replan', rp), ('goalstep', gs)):
                for ep, r in src.items():
                    pooled[model][k][(task, ep)] = r
            rows_out.append(dict(
                task=task,
                model=model,
                expected=50,
                taskcmd=dict(completed=len(tc), successes=sum(int(bool(r['success'])) for r in tc.values())),
                taskcmd_replan=dict(
                    completed=len(rp),
                    successes=sum(int(bool(r['success'])) for r in rp.values()),
                    mean_calls=round(mean(r['policy_call_count'] for r in rp.values()), 2) if rp else None,
                ),
                goalstep=dict(
                    completed=len(gs),
                    successes=sum(int(bool(r['success'])) for r in gs.values()),
                    mean_calls=round(mean(r['policy_call_count'] for r in gs.values()), 2) if gs else None,
                ),
                replan_minus_taskcmd=paired_diff(rp, tc),
                goalstep_minus_replan=paired_diff(gs, rp),
                goalstep_minus_taskcmd=paired_diff(gs, tc),
            ))

    pooled_summary = {}
    for model in cell_mod.REPLAN_MODELS:
        tc_all = pooled[model]['taskcmd']
        rp_all = pooled[model]['taskcmd_replan']
        gs_all = pooled[model]['goalstep']
        pooled_summary[model] = dict(
            expected=200,
            taskcmd=dict(completed=len(tc_all), successes=sum(int(bool(r['success'])) for r in tc_all.values())),
            taskcmd_replan=dict(completed=len(rp_all), successes=sum(int(bool(r['success'])) for r in rp_all.values())),
            goalstep=dict(completed=len(gs_all), successes=sum(int(bool(r['success'])) for r in gs_all.values())),
            replan_minus_taskcmd=bootstrap_ci_pp(
                {k: int(bool(rp_all[k]['success'])) - int(bool(tc_all[k]['success'])) for k in set(rp_all) & set(tc_all)}
            ),
            replan_minus_taskcmd_pp=round(
                100.0 * mean(int(bool(rp_all[k]['success'])) - int(bool(tc_all[k]['success'])) for k in set(rp_all) & set(tc_all)), 4
            ) if (set(rp_all) & set(tc_all)) else None,
            goalstep_minus_replan_ci95_pp=bootstrap_ci_pp(
                {k: int(bool(gs_all[k]['success'])) - int(bool(rp_all[k]['success'])) for k in set(gs_all) & set(rp_all)}
            ),
            goalstep_minus_replan_pp=round(
                100.0 * mean(int(bool(gs_all[k]['success'])) - int(bool(rp_all[k]['success'])) for k in set(gs_all) & set(rp_all)), 4
            ) if (set(gs_all) & set(rp_all)) else None,
        )

    report = dict(
        utc=now_utc(),
        status='COMPLETE' if done_cells == 8 else 'RUNNING_OR_QUEUED',
        complete=done_cells == 8,
        marker='claude-goalstep-final-replan-trigger-20261120',
        cells_complete=done_cells,
        cells_total=8,
        excluded_tasks={'click_bell': 'Excluded per BELL_EXPERT_ACCEPTANCE.json (0/10 expert acceptance)'},
        per_cell=rows_out,
        pooled_4tasks=pooled_summary,
    )
    eae_launch.atomic(OUT / 'TASKCMD_REPLAN_REPORT.json', report)

    def fmt_d(d):
        if not d or not d.get('n'):
            return '待完成'
        return f"{d['delta_pp']:+.1f}pp [{d['ci95_pp'][0]:+.1f}, {d['ci95_pp'][1]:+.1f}]"

    lines = [
        '# `taskcmd_replan` 重规划频率控制实验报告（拆解重规划触发 vs. 步骤文本替换）',
        '',
        f'- 更新时间（UTC）：`{report["utc"]}`',
        f'- 状态：**`{report["status"]}`**（已完成单元：`{done_cells}/8`，共 `400` 场）',
        '- 设计：保持原整任务指令 `scene["language"]` 不变，仅在 `semantic_monitor` 检测到语义步推进时立即重规划（`step_advance_immediate_replan_v2`），与 `taskcmd`（固定 50 步执行）及 `goalstep`（语义步推进重规划 + 步级指令替换）逐场景配对。',
        '- 注：`click_bell` 因专家回放门控 `0/10 FAIL`（见 `BELL_EXPERT_ACCEPTANCE.json`）按登记排除。',
        '',
        '## 1. 四任务 × 双模型逐任务对照表（每格 `/50` 场）',
        '',
        '| 任务 | 模型 | `taskcmd` (`fixed50`) | `taskcmd_replan` (仅重规划) | `goalstep` (重规划+步指令) | 仅重规划效应 (`replan - taskcmd`) | 步指令净效应 (`goalstep - replan`) |',
        '|---|---|---:|---:|---:|---:|---:|',
    ]
    for r in rows_out:
        rp_str = f"{r['taskcmd_replan']['successes']}/{r['taskcmd_replan']['completed']}"
        lines.append(
            f"| `{r['task']}` | `{r['model']}` | {r['taskcmd']['successes']}/50 | {rp_str} "
            f"| {r['goalstep']['successes']}/50 | {fmt_d(r['replan_minus_taskcmd'])} | {fmt_d(r['goalstep_minus_replan'])} |"
        )
    lines += [
        '',
        '## 2. 四任务汇总（每模型 `/200` 场）',
        '',
    ]
    for m in cell_mod.REPLAN_MODELS:
        p = pooled_summary[m]
        lines.append(
            f"- `{m}`：`taskcmd = {p['taskcmd']['successes']}/200`，"
            f"`taskcmd_replan = {p['taskcmd_replan']['successes']}/{p['taskcmd_replan']['completed']}`，"
            f"`goalstep = {p['goalstep']['successes']}/200`；"
            f"`replan - taskcmd = {p['replan_minus_taskcmd_pp']}pp` {p['replan_minus_taskcmd']}，"
            f"`goalstep - replan = {p['goalstep_minus_replan_pp']}pp` {p['goalstep_minus_replan_ci95_pp']}"
        )
    md = '\n'.join(lines) + '\n'
    (OUT / 'TASKCMD_REPLAN_RESULTS.md').write_text(md)
    (LOG / 'TASKCMD_REPLAN_RESULTS.md').write_text(md)
    return report


def maybe_append_ledger(nocf_rep, held8_rep, replan_rep):
    receipt = OUT / 'LEDGER_APPEND_RECEIPT.json'
    if receipt.exists() or not (nocf_rep['complete'] and held8_rep['complete'] and replan_rep['complete']):
        return
    spec = importlib.util.spec_from_file_location('converge_ledger', E / 'eval/results_ledger_20261030.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    c_all = nocf_rep['comparisons']['complete100']['all50']
    entries = [
        dict(
            evaluation_id='converge2x2_20261120__nocf_full50_r0',
            name='nocf_20261110_{plain,bn}_s42 historical50 execute50 x100',
            status='COMPLETE',
            seed=42,
            observed_utc=nocf_rep['utc'],
            eval_machine='a100-1/2/3 idle-GPU pool',
            eval_batch='converge-2x2-20261120-r0 (claude-nocf-full50-go-20261120)',
            data_change='No new training; completes 2x2 factorial whole-task benchmark on frozen 50x100 r0 panel',
            train_machine_batch='Existing nocf_20261110_{plain,bn}_s42/9000',
            eval_set_n='50 tasks x 100 scenes x 2 models = 10000 episodes',
            whole=(
                f"nocf_plain={c_all['models']['nocf_plain']['successes']}/5000, "
                f"nocf_bn={c_all['models']['nocf_bn']['successes']}/5000, "
                f"2x2_interaction={c_all['interaction_2x2']['delta_pp']:+.2f}pp"
            ),
            verdict='Completes B0 + 2x2 whole-task factorial table.',
            sources=[str(OUT / 'NOCF_FULL50_REPORT.json'), str(OUT / 'REGISTRATION.json')],
        ),
        dict(
            evaluation_id='converge2x2_20261120__held8_and_replan',
            name='held8 r0 closure (nocf_bn, sup_s42, ctrl_s42) + taskcmd_replan 4x50x2',
            status='COMPLETE',
            seed=42,
            observed_utc=replan_rep['utc'],
            eval_machine='a100-1/2/3 idle-GPU pool',
            eval_batch='converge-2x2-20261120-r0',
            data_change='No new training; closes held8 r0 2x2/G3 cells and semantic_step_gate replan-only control',
            train_machine_batch='nocf_20261110_bn_s42/9000, wrist_{sup,ctrl}_s42/3000, scaleup_{plain,bottleneck}_s42/9000',
            eval_set_n='24 held8 cells (480 eps) + 8 taskcmd_replan cells (400 eps)',
            whole=f"G3={held8_rep['g3_gate']['status'] if held8_rep.get('g3_gate') else 'NA'}",
            verdict='Completes held8 2x2 + wrist G3 + taskcmd_replan diagnostic control.',
            sources=[str(OUT / 'HELD8_CONVERGE_REPORT.json'), str(OUT / 'TASKCMD_REPLAN_REPORT.json')],
        ),
    ]
    res = module.append(entries)
    eae_launch.atomic(receipt, dict(utc=now_utc(), entries=entries, response=res))


def main():
    manifest = cell_mod.load(cell_mod.register())
    cached_held8 = read_opt(OUT / 'HELD8_CONVERGE_REPORT.json')
    held8_rep = cached_held8 if cached_held8.get('complete') is True else build_held8_report(manifest)
    cached_replan = read_opt(OUT / 'TASKCMD_REPLAN_REPORT.json')
    replan_rep = cached_replan if (
        cached_replan.get('complete') is True
        and cached_replan.get('pooled_4tasks', {}).get('expanded_plain', {}).get('taskcmd', {}).get('completed') == 200
    ) else build_replan_report(manifest)
    nocf_rep = build_nocf50_report(manifest)
    maybe_append_ledger(nocf_rep, held8_rep, replan_rep)
    summary = dict(
        utc=now_utc(),
        held8=f"{held8_rep['cells_complete']}/{held8_rep['cells_total']}",
        replan=f"{replan_rep['cells_complete']}/{replan_rep['cells_total']}",
        nocf50=f"{nocf_rep['cells_complete']}/{nocf_rep['cells_total']}",
        nocf_episodes=dict(
            nocf_plain=nocf_rep['completed']['nocf_plain'],
            nocf_bn=nocf_rep['completed']['nocf_bn'],
        ),
    )
    eae_launch.atomic(OUT / 'QUEUE_OVERVIEW.json', summary)
    eae_launch.atomic(LOG / 'status/CONVERGE2X2_OVERVIEW.json', summary)
    print(json.dumps(summary, indent=2))


if __name__ == '__main__':
    main()
