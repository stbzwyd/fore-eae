"""Score the beside discrimination test.

Per model: label counts over the 50 frozen scenes, plus the paired relation_s42 - ctrl_s42
difference with a scene-level bootstrap interval. Labels are defined in worker_beside.py.
"""
import json
import random
from collections import Counter, defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
OUT = HERE / 'runs'
TASK = 'stack_blocks_three'
MODELS = ('relation_s42', 'ctrl_s42', 'expanded_bn')
LABELS = ('beside_row', 'beside_other', 'other', 'on', 'never')


def load():
    rows = defaultdict(dict)
    for path in sorted(OUT.glob(f'*/{TASK}/episodes/{TASK}/episode*/result.json')):
        row = json.loads(path.read_text())
        rows[row['model']].setdefault(row['episode'], row)
    return rows


def rate(rows, label, episodes=None):
    eps = sorted(rows) if episodes is None else episodes
    hits = sum(rows[ep]['verdict']['label'] in label for ep in eps)
    return hits, len(eps)


def bootstrap_diff(a, b, episodes, label, n=5000, seed=42):
    rng = random.Random(seed)
    diffs = []
    for _ in range(n):
        sample = [episodes[rng.randrange(len(episodes))] for _ in episodes]
        diffs.append(sum(a[ep]['verdict']['label'] in label for ep in sample)
                     - sum(b[ep]['verdict']['label'] in label for ep in sample))
    diffs.sort()
    return diffs[int(0.025 * n)], diffs[int(0.975 * n)]


def main():
    rows = load()
    out = {}
    for model in MODELS:
        have = rows.get(model, {})
        counts = Counter(r['verdict']['label'] for r in have.values())
        out[model] = dict(done=len(have),
                          counts={k: counts.get(k, 0) for k in LABELS},
                          beside_pct=round(100 * counts.get('beside_row', 0) / max(len(have), 1), 1),
                          on_pct=round(100 * counts.get('on', 0) / max(len(have), 1), 1),
                          reached=len(have) - counts.get('never', 0),
                          beside_cond_pct=round(100 * counts.get('beside_row', 0) /
                                                max(len(have) - counts.get('never', 0), 1), 1))
    for name in ('relation_s42', 'ctrl_s42', 'expanded_bn'):
        if name in rows:
            reached = [ep for ep, r in rows[name].items() if r['verdict']['label'] != 'never']
            hit = sum(rows[name][ep]['verdict']['label'] == 'beside_row' for ep in reached)
            out[name]['beside_given_reached'] = dict(hit=hit, n=len(reached))
    a, b = rows.get('relation_s42', {}), rows.get('ctrl_s42', {})
    shared = sorted(set(a) & set(b))
    if shared:
        for tag, label in (('beside_row', ('beside_row',)), ('on', ('on',)),
                           ('beside_row+beside_other', ('beside_row', 'beside_other'))):
            ha, _ = rate(a, label, shared)
            hb, _ = rate(b, label, shared)
            lo, hi = bootstrap_diff(a, b, shared, label)
            out.setdefault('paired', {})[tag] = dict(
                n=len(shared), relation=ha, ctrl=hb,
                diff_pp=round(100 * (ha - hb) / len(shared), 1),
                ci95_pp=[round(100 * lo / len(shared), 1), round(100 * hi / len(shared), 1)])
    print(json.dumps(out, indent=2, ensure_ascii=False))
    (HERE / 'RESULTS.json').write_text(json.dumps(out, indent=2, ensure_ascii=False) + '\n')


if __name__ == '__main__':
    main()
