"""G1 (offline, proprio only): can the policy's own state history tell, while an E1 episode is still running, that it
will fail? If even joint/gripper telemetry flags failures early, a learned check query with images should do at least
as well, and G2 (g2_retry.py) says how much an early retry can rescue.

Data: every completed episode of B0-equivalent E1 arms (policy actions = B0 samples: fixed exec10/25/50, bon over B0
samples with the frozen/LoRA-gated checkers, logA_mlp_fix), official scenes dev8 x 20. Each policy call at command t
(the call boundaries of that run) of a still-running episode is one example; label = the episode fails.
All failures run to the official step limit, so "still running late" is itself informative (and legitimately
online); features include t / step_limit and the task.
Features at t (state s = joint_action vector before command t, 14 = 2 x (6 joints + gripper)):
  t/L, s[t], per arm: |s[t]-s[t-w]| for w in 25/50/100, path length over the last 100 commands, path/displacement
  ratio (looping), gripper min/max over the last 100, task one-hot.
Model: sklearn HistGradientBoosting, 5-fold GroupKFold by scene (task, episode) so no scene is in train and test.
Baseline: the same model on t/L + task only ("taking too long" detector); proprio is useful only where it beats it.
Reports (for both feature sets):
  1. AUROC of the call-level score by t/L bucket (among episodes still running).
  2. Episode alarm: threshold the score so that at most 10% (20%) of successful episodes ever alarm; fraction of
     failures alarmed by t/L <= 0.25 / 0.5 / 0.75 (the G2 branch points), per task.
  SIM python (has sklearn): python g1_proprio.py [--runs ...] > results/g1_proprio.txt
"""
import argparse
import collections
import json
from pathlib import Path

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold

HERE = Path(__file__).resolve().parent
RUNS = ['e1_b0_exec10_dev1', 'e1_b0_exec10_dev2', 'e1_b0_exec25_dev1', 'e1_b0_exec25_dev2', 'e1_b0_exec50_dev1',
        'e1fix_bon4_medoid_dev8', 'e1fix_bon4_random_dev8', 'e1fix_bon4_score_dev8', 'e1fix_bon8_random_dev8',
        'e1fix_bon8_score_dev8', 'e1q_bon4_score_dev8', 'e1q_bon8_score_dev8', 'logA_mlp_fix_dev8']
ARMS = (slice(0, 6), slice(7, 13))
GRIPPERS = (6, 13)


def features(states, t, limit, task_index, n_tasks):
    s = states
    f = [t/limit, *s[t]]
    for arm, g in zip(ARMS, GRIPPERS):
        for w in (25, 50, 100):
            f.append(np.linalg.norm(s[t, arm]-s[max(t-w, 0), arm]))
        seg = s[max(t-100, 0):t+1, arm]
        path = np.linalg.norm(np.diff(seg, axis=0), axis=-1).sum() if len(seg) > 1 else 0.0
        f += [path, path/(np.linalg.norm(seg[-1]-seg[0])+1e-3)]
        grip = s[max(t-100, 0):t+1, g]
        f += [grip.min(), grip.max()]
    onehot = np.zeros(n_tasks); onehot[task_index] = 1
    return np.concatenate([f, onehot])


def load(runs):
    episodes = []
    for run in runs:
        for p in sorted((HERE/'results'/run).glob('*/episode*/result.json')):
            r = json.loads(p.read_text())
            if not r.get('complete'):
                continue
            with np.load(p.parent/'physical_trajectory.npz') as z:
                states = z['command_policy_state']
            episodes.append(dict(run=run, task=r['task'], episode=r['episode'], fail=not r['success'],
                                 limit=r['step_limit'], calls=[c['command_index'] for c in r['calls']], states=states))
    return episodes


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--runs', nargs='+', default=RUNS)
    args = parser.parse_args()
    episodes = load(args.runs)
    tasks = sorted({e['task'] for e in episodes})
    X, y, groups, meta = [], [], [], []
    for i, e in enumerate(episodes):
        for t in e['calls']:
            if t >= len(e['states']):
                continue
            X.append(features(e['states'], t, e['limit'], tasks.index(e['task']), len(tasks)))
            y.append(e['fail']); groups.append(f"{e['task']}/{e['episode']}"); meta.append((i, t/e['limit']))
    X, y = np.asarray(X, np.float32), np.asarray(y)
    print(f'runs {len(args.runs)}  episodes {len(episodes)}  failures {sum(e["fail"] for e in episodes)}  calls {len(y)}')
    time_task = np.r_[0, np.arange(X.shape[1]-len(tasks), X.shape[1])]
    for label, cols in (('proprio + time + task', slice(None)), ('baseline: time + task only', time_task)):
        print(f'\n=== {label}')
        report(X[:, cols], y, groups, meta, episodes, tasks)


def report(X, y, groups, meta, episodes, tasks):
    score = np.zeros(len(y))
    for train, test in GroupKFold(5).split(X, y, groups):
        model = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, max_leaf_nodes=31, l2_regularization=1.0)
        model.fit(X[train], y[train]); score[test] = model.predict_proba(X[test])[:, 1]
    frac = np.array([m[1] for m in meta])
    print('\n1. call-level AUROC by t/L bucket (episodes still running at t)')
    print(f"{'t/L':>12s} {'calls':>7s} {'fail%':>6s} {'AUROC':>6s}")
    for lo, hi in ((0, .05), (.05, .125), (.125, .25), (.25, .375), (.375, .5), (.5, .75), (.75, 1.01), (0, 1.01)):
        m = (frac >= lo) & (frac < hi)
        if m.sum() and 0 < y[m].mean() < 1:
            print(f'{lo:5.3f}-{min(hi, 1):5.3f} {m.sum():7d} {y[m].mean()*100:5.1f}% {roc_auc_score(y[m], score[m]):6.3f}')
    # episode alarm: first call whose score exceeds the threshold
    by_episode = collections.defaultdict(list)
    for (i, f), sc in zip(meta, score):
        by_episode[i].append((f, sc))
    peak = {i: max(sc for _, sc in v) for i, v in by_episode.items()}
    succ_peaks = np.array([peak[i] for i in by_episode if not episodes[i]['fail']])
    for fpr in (0.1, 0.2):
        thr = np.quantile(succ_peaks, 1-fpr)
        print(f'\n2. episode alarm at threshold {thr:.3f} (successful episodes ever alarming: {np.mean(succ_peaks > thr):.2f})')
        print(f"{'task':22s} {'fails':>5s}  alarmed by t/L<=0.25 / 0.5 / 0.75 / ever")
        for t in tasks + ['ALL']:
            fails = [i for i in by_episode if episodes[i]['fail'] and (t == 'ALL' or episodes[i]['task'] == t)]
            if not fails:
                continue
            first = [min((f for f, sc in by_episode[i] if sc > thr), default=np.inf) for i in fails]
            print(f'{t:22s} {len(fails):5d}  ' + ' / '.join(f'{np.mean(np.array(first) <= b):.2f}' for b in (0.25, 0.5, 0.75, np.inf)))


if __name__ == '__main__':
    main()
