"""E5 detection, paired closed-loop following, and first-chunk oracle reports.

No training or simulator dependencies. Confidence intervals resample whole (task, episode) scenes.
Only identical expert hashes AND identical semantic instructions are used in paired comparisons.
"""
import argparse
import collections
import json
from pathlib import Path

import numpy as np

from eae_launch import atomic
from step_artifacts import digest
from step_e0_report import follow

HERE = Path(__file__).resolve().parent


def auc(labels, scores, weights=None):
    """Mann-Whitney AUROC, including half credit for tied scores and optional scene weights."""
    y, s = np.asarray(labels, bool), np.asarray(scores, float)
    if not len(y): return None
    w = np.ones(len(y)) if weights is None else np.asarray(weights, float)
    order = np.argsort(s, kind='stable'); y, s, w = y[order], s[order], w[order]
    starts = np.r_[0, np.flatnonzero(np.diff(s))+1]
    pos = np.add.reduceat(w*y, starts); neg = np.add.reduceat(w*~y, starts)
    denominator = pos.sum()*neg.sum()
    return float(np.sum(pos*(np.cumsum(neg)-neg/2))/denominator) if denominator else None


def cluster_stat(rows, statistic, repeats=2000):
    if not rows: return dict(value=None, ci95=None, n=0, scenes=0, bootstrap_valid=0)
    scenes = list(dict.fromkeys(r['scene'] for r in rows))
    scene_index = {s: i for i, s in enumerate(scenes)}
    idx = np.asarray([scene_index[r['scene']] for r in rows])
    estimate = statistic(np.ones(len(rows)))
    rng = np.random.default_rng(5)
    values = []
    for _ in range(repeats):
        weights = np.bincount(rng.integers(len(scenes), size=len(scenes)), minlength=len(scenes))[idx]
        value = statistic(weights)
        if value is not None and np.isfinite(value): values.append(value)
    return dict(value=estimate, ci95=np.quantile(values, [.025, .975]).tolist() if values else None,
                n=len(rows), scenes=len(scenes), bootstrap_valid=len(values))


def mean_stat(rows, key, repeats):
    values = np.asarray([r[key] for r in rows], float)
    return cluster_stat(rows, lambda w: float(np.average(values, weights=w)), repeats)


def auc_stat(rows, key, repeats):
    y, s = [r['follow'] for r in rows], [r[key] for r in rows]
    return cluster_stat(rows, lambda w: auc(y, s, w), repeats)


def threshold_scan(rows, key):
    if not rows: return []
    y = np.asarray([r['follow'] for r in rows], bool)
    scores = np.asarray([r[key] for r in rows])
    thresholds = np.unique(np.r_[np.nextafter(scores.min(), -np.inf), np.quantile(scores, np.linspace(0, 1, 21)),
                                 np.nextafter(scores.max(), np.inf)])
    out = []
    for threshold in thresholds:
        selected = scores >= threshold
        tp, predicted = int((selected & y).sum()), int(selected.sum())
        out.append(dict(threshold=float(threshold), precision=tp/predicted if predicted else None,
                        recall=tp/int(y.sum()) if y.any() else None, selected=predicted, positives=int(y.sum()), n=len(y)))
    return out


def load_closed(root, baseline=None):
    rows, skipped, missing = [], [], []
    for path in sorted(root.glob('*/episode*/result.json')):
        result = json.loads(path.read_text())
        scene = f"{result['task']}/{result['episode']}"
        if result.get('skipped'):
            skipped.append(scene); continue
        cache = path.parent/'expert.pkl'
        sha = digest(cache) if cache.exists() else None
        original = baseline/result['task']/path.parent.name/'expert.pkl' if baseline else None
        paired_e0 = bool(sha and original and original.exists() and digest(original) == sha)
        for r in result['rollouts']:
            trace_path = path.parent/f"step{r['step']}_{r['condition']}.npz"
            if not trace_path.exists():
                missing.append(str(trace_path)); continue
            row = dict(r, scene=scene, task=result['task'], episode=result['episode'], expert_sha256=sha, paired_e0=paired_e0,
                       key=(scene, r['step'], r['condition']))
            with np.load(trace_path) as data:
                arm_f, object_f = follow(r, data, result['objects'])
                row['follow'] = arm_f if r['condition'] == 'arm' else object_f if r['condition'] == 'object' else None
                if 'check' in data and len(data['check']):
                    check, true, chosen = data['check'], data['check_true'], data['chosen'].astype(int)
                    selected = check[np.arange(len(check)), chosen]
                    selected_true = true[np.arange(len(check)), chosen]
                    row.update(score=float(selected[0, 0]), margin=float(selected[0, 0]-selected_true[0, 0]),
                               max_score=float(selected[:, 0].max()), max_any_candidate_score=float(check[..., 0].max()),
                               check=selected.tolist(), call_start=data['call_start'].tolist(),
                               call_executed=data['call_executed'].tolist())
            rows.append(row)
    spec_path = root/'spec.json'
    spec = json.loads(spec_path.read_text()) if spec_path.exists() else {}
    expected = len(spec.get('tasks', []))*len(spec.get('episodes', []))
    completed = len(list(root.glob('*/episode*/result.json')))
    return rows, dict(path=str(root), completed=completed, expected=expected, complete=bool(expected and completed == expected),
                      skipped=skipped, missing_traces=missing, paired_e0_scenes=len({r['scene'] for r in rows if r['paired_e0']}))


def detection(rows, repeats):
    out = {}
    for condition in ('arm', 'object'):
        rs = [r for r in rows if r['condition'] == condition and r['follow'] is not None and 'score' in r]
        out[condition] = dict(follow=mean_stat(rs, 'follow', repeats), score_auroc=auc_stat(rs, 'score', repeats),
                              margin_auroc=auc_stat(rs, 'margin', repeats),
                              can_follow_executed=threshold_scan(rs, 'max_score'),
                              can_follow_any_candidate=threshold_scan(rs, 'max_any_candidate_score'))
    return out


def calibration(rows, repeats, done_within=25):
    progress, done, censored_progress, censored_done = [], [], 0, 0
    for r in rows:
        if r['condition'] != 'step' or 'check' not in r: continue
        success_at = r['success_at']
        for start, prediction in zip(r['call_start'], r['check']):
            if success_at is not None:
                target = min(start/max(success_at, 1), 1.)
                progress.append(dict(scene=r['scene'], prediction=prediction[1], target=target, error=abs(prediction[1]-target)))
            else:
                censored_progress += 1
            # The done head predicts completion within ck_done_within=25 actions, not completion at query time.
            if success_at is None and r['actions']-start < done_within:
                censored_done += 1; continue
            label = bool(success_at is not None and success_at <= start+done_within)
            done.append(dict(scene=r['scene'], prediction=prediction[2], target=float(label), follow=label,
                             brier=(prediction[2]-label)**2, correct=float((prediction[2] >= .5) == label)))
    def bins(rs):
        return [dict(lo=i/10, hi=(i+1)/10, n=len(group), predicted=float(np.mean([r['prediction'] for r in group])) if group else None,
                     actual=float(np.mean([r['target'] for r in group])) if group else None)
                for i in range(10) for group in [[r for r in rs if i/10 <= r['prediction'] and (r['prediction'] < (i+1)/10 or i == 9)]]]
    return dict(progress_target='elapsed actions / success_at, successful rollouts only; temporal proxy, not geometric progress',
                progress_mae=mean_stat(progress, 'error', repeats), progress_bins=bins(progress), progress_censored=censored_progress,
                done_target=f'first step success within {done_within} actions from the query',
                done_auroc=auc_stat(done, 'prediction', repeats), done_brier=mean_stat(done, 'brier', repeats),
                done_accuracy=mean_stat(done, 'correct', repeats), done_bins=bins(done), done_censored=censored_done)


def closed_summary(rows, repeats):
    out = {}
    for c in ('step', 'arm', 'object'):
        rs = [r for r in rows if r['condition'] == c]
        out[c] = dict(demo_step=mean_stat(rs, 'success', repeats),
                      follow=mean_stat([r for r in rs if r['follow'] is not None], 'follow', repeats))
    return out


def paired_comparison(first, score, repeats):
    index = {r['key']: r for r in first}
    groups, excluded = collections.defaultdict(list), collections.Counter()
    for r in score:
        a = index.get(r['key'])
        if a is None: excluded['missing_first'] += 1; continue
        if not a['expert_sha256'] or a['expert_sha256'] != r['expert_sha256']:
            excluded['different_or_missing_expert'] += 1; continue
        if any(a.get(k) != r.get(k) for k in ('instruction', 'frames', 'instruction_frames')):
            excluded['different_instruction'] += 1; continue
        for metric, key in (('follow', 'follow'), ('demo_step', 'success')):
            if a[key] is None or r[key] is None: continue
            groups[r['condition'], metric].append(dict(scene=r['scene'], first=float(a[key]), score=float(r[key]),
                                                        delta=float(r[key])-float(a[key])))
    out = {}
    for (condition, metric), rs in groups.items():
        out[f'{condition}/{metric}'] = dict(first=mean_stat(rs, 'first', repeats), score=mean_stat(rs, 'score', repeats),
            difference=mean_stat(rs, 'delta', repeats), wins=sum(r['delta'] > 0 for r in rs),
            losses=sum(r['delta'] < 0 for r in rs), ties=sum(r['delta'] == 0 for r in rs))
    return dict(metrics=out, excluded=dict(excluded))


def oracle_report(root, repeats):
    groups = collections.defaultdict(list)
    conditions = list(root.glob('*/episode*/step*_*.json')) if root else []
    for path in sorted(conditions):
        if path.name.endswith('.partial.json'): continue
        row = json.loads(path.read_text())
        if not row.get('complete'): continue
        candidates = row['candidates']
        if any(c['follow'] is None for c in candidates): continue
        y = np.asarray([c['follow'] for c in candidates], bool)
        scores = np.asarray([c['score_inst'] for c in candidates])
        delta = scores-np.asarray([c['score_true'] for c in candidates])
        r = dict(scene=f'{path.parent.parent.name}/{path.parent.name}', first=float(y[0]),
                 score=float(y[np.argmax(scores)]), random=float(y.mean()), ranking_auc=auc(y, scores),
                 margin_ranking_auc=auc(y, delta), n=len(y))
        for n in (1, 4, 8, 16):
            if len(y) >= n: r[f'oracle@{n}'] = float(y[:n].any())
        groups[row['condition']].append(r)
    out = {}
    for condition in ('arm', 'object'):
        rs = groups[condition]
        out[condition] = {key: mean_stat([r for r in rs if key in r and r[key] is not None], key, repeats)
                          for key in ('first', 'score', 'random', 'oracle@1', 'oracle@4', 'oracle@8', 'oracle@16',
                                      'ranking_auc', 'margin_ranking_auc')}
        out[condition]['ranking_single_class_excluded'] = sum(r['ranking_auc'] is None for r in rs)
        out[condition]['conditions'] = len(rs)
    return out


def coverage(root):
    spec_path = root/'spec.json'
    spec = json.loads(spec_path.read_text()) if spec_path.exists() else {}
    expected = len(spec.get('tasks', []))*len(spec.get('episodes', []))
    results = [json.loads(p.read_text()) for p in root.glob('*/episode*/result.json')]
    return dict(path=str(root), completed=len(results), expected=expected, complete=bool(expected and len(results) == expected),
                skipped=[f"{r['task']}/{r['episode']}" for r in results if r.get('skipped')])


def conclusions(oracle):
    out = {}
    for condition, data in oracle.items():
        upper, first, score = [data[k]['value'] for k in ('oracle@16', 'first', 'score')]
        if upper is None: message = 'No complete N=16 oracle evidence yet.'
        elif condition == 'arm' and upper < .2:
            message = 'Arm oracle@16 < 20%: this first-chunk sampler rarely produces following actions; discuss Stage 3 data/training.'
        elif upper-first >= .1 and upper-score <= .05:
            message = 'Oracle exceeds first by >= 10 points and score is within 5 points of oracle; inspect paired closed-loop gains.'
        elif upper-first >= .1:
            message = 'Candidate coverage improves but selection leaves a gap; inspect checker ranking before training.'
        else: message = 'No large first-chunk oracle gain; use the confidence intervals and closed-loop evidence.'
        out[condition] = message
    return out


def render(report):
    lines = ['E5 step following report', 'All rates below include scene-bootstrap 95% CIs in report.json.',
             'Oracle is open-loop 50 actions; closed-loop is exec25. These are different horizons.', '']
    if report.get('preliminary'): lines.append('PRELIMINARY: at least one E5 panel is incomplete.')
    def fmt(stat):
        if stat['value'] is None: return f"unavailable (n={stat['n']})"
        ci = stat['ci95']
        interval = f' [{ci[0]:.3f}, {ci[1]:.3f}]' if ci else ''
        return f"{stat['value']:.3f}{interval} (n={stat['n']})"
    for name, source in report['sources'].items(): lines.append(f'{name}: {json.dumps(source)}')
    for c in ('arm', 'object'):
        d = report['detection']['all'][c]
        lines += ['', f'{c} detection: score AUROC {fmt(d["score_auroc"])}; margin AUROC {fmt(d["margin_auroc"])}']
        for key in ('first', 'score', 'random', 'oracle@1', 'oracle@4', 'oracle@8', 'oracle@16', 'ranking_auc'):
            lines.append(f'{c} {key}: {fmt(report["oracle"][c][key])}')
        lines.append(report['conclusions'][c])
    for key, data in report['closed_loop']['paired']['metrics'].items():
        lines.append(f'{key}: first {fmt(data["first"])}; score {fmt(data["score"])}; delta {fmt(data["difference"])}; '
                     f'wins/losses/ties {data["wins"]}/{data["losses"]}/{data["ties"]}')
    return '\n'.join(lines)+'\n'


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--first', type=Path, default=HERE/'results/e5_first_n8')
    parser.add_argument('--score', type=Path, default=HERE/'results/e5_score_n8')
    parser.add_argument('--oracle', type=Path, default=HERE/'results/e5_oracle_n16')
    parser.add_argument('--baseline', type=Path, default=HERE/'results/e0_b0_dev8')
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--bootstrap', type=int, default=2000)
    args = parser.parse_args()
    if args.bootstrap < 1: parser.error('--bootstrap must be positive')
    first_spec = args.first/'spec.json'
    if first_spec.exists() and json.loads(first_spec.read_text()).get('select') != 'first':
        parser.error('detection requires a select=first control')
    first, first_meta = load_closed(args.first, args.baseline)
    score, score_meta = load_closed(args.score, args.baseline)
    baseline, base_meta = load_closed(args.baseline, args.baseline)
    oracle = oracle_report(args.oracle, args.bootstrap)
    oracle_meta = coverage(args.oracle)
    report = dict(sources=dict(first=first_meta, score=score_meta, baseline=base_meta, oracle=oracle_meta),
        preliminary=not all(m['complete'] for m in (first_meta, score_meta, oracle_meta)),
        detection={name: detection(rs, args.bootstrap) for name, rs in (
            ('all', first), ('paired_e0', [r for r in first if r['paired_e0']]), ('replanned', [r for r in first if not r['paired_e0']]))},
        calibration=calibration(first, args.bootstrap),
        closed_loop=dict(first=closed_summary(first, args.bootstrap), score=closed_summary(score, args.bootstrap),
            paired=paired_comparison(first, score, args.bootstrap), first_vs_e0=paired_comparison(baseline, first, args.bootstrap)),
        oracle=oracle, conclusions=conclusions(oracle))
    atomic(args.out, report)
    args.out.with_suffix('.txt').write_text(render(report))
    print(render(report))


if __name__ == '__main__':
    main()
