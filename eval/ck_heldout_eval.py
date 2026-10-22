#!/usr/bin/env python3
"""Step check outputs on held-out rendered replays (ck_heldout_data.py), with the training metrics' definitions.

One sample per saved frame inside a step (training-caption steps, merge=True): the frame's images and state, the
step caption as prompt, and as alternatives (as Pi0._ck_loss / StepCheckDataset):
  other  : the expert chunk of a random frame of another step, arm joints shifted to start at the current state
  freeze / stretch / gripper_hold : perturbations of the true chunk in model space (Pi0._fs_negatives; masked when
           the mean squared change over the 14 real dims is <= fs_neg_min_change)
  cf     : the true chunk under one counterfactual caption of each kind (arm, object, motion, other_step)
Metrics: true-pair score above each alternative (cf_acc per kind and pooled; other_acc; perturbation accs), the
training ck_acc (above every valid alternative, with one counterfactual of a random kind), progress MAE and done
accuracy (step ends within ck_done_within actions); per task, with a scene-level bootstrap 95% CI for the pooled
rates.

  python ck_heldout_eval.py --data results/ck_heldout/e0 --checkpoint <step dir> --variant check --out <json>
"""
import argparse
import collections
import json
from pathlib import Path
import sys
import time

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent/'training'))
import eae_config  # noqa: E402

KINDS = ('arm', 'object', 'motion', 'other_step')
PERTURB = ('freeze', 'stretch', 'gripper_hold')
P = 1 + len(KINDS)  # prompts per sample (padded with the caption)
C = 2 + len(PERTURB)  # chunks per prompt: true, other, perturbations


def chunk(qpos, frame):
    import numpy as np
    return qpos[np.minimum(np.arange(frame+1, frame+51), len(qpos)-1)]


def perturb(actions, rng, model_cfg):
    """Pi0._fs_negatives on one model-space chunk (ah, ad) -> (n, ah, ad), valid (n,)."""
    import numpy as np
    horizon, steps, out = len(actions), np.arange(len(actions)), []
    for kind in PERTURB:
        if kind == 'freeze':
            out.append(actions[np.minimum(steps, rng.integers(5, horizon//2+1))])
        elif kind == 'stretch':
            out.append(actions[steps//2])
        else:
            held = actions.copy(); held[:, list(model_cfg.fs_gripper_dims)] = actions[:1, list(model_cfg.fs_gripper_dims)]
            out.append(held)
    out = np.stack(out)
    real = model_cfg.fs_real_action_dim
    change = np.mean(np.square(out[..., :real]-actions[None, :, :real]), axis=(-1, -2))
    return out, change > model_cfg.fs_neg_min_change


def samples(meta, data, model_cfg):
    """Check samples of one scene: dict(frame, shot, step, prompts, kinds, chunks raw (2, 50, 14), other_valid, labels)."""
    import numpy as np
    qpos, steps, out = data['qpos'], meta['steps'], []
    n = len(qpos)
    spans = [(s['start'], min(s['end'], n)) for s in steps]
    for shot, frame in enumerate(data['shot_frames']):
        frame = int(frame)
        k = next((i for i, (lo, hi) in enumerate(spans) if lo <= frame < hi), None)
        if k is None: continue
        lo, hi = spans[k]
        rng = np.random.default_rng(np.random.SeedSequence([meta['seed'], meta['episode'], frame]))
        others = [i for i, (a, b) in enumerate(spans) if i != k and b > a]
        other, other_valid = np.zeros((50, 14), np.float32), False
        if others:
            a, b = spans[others[rng.integers(len(others))]]
            j = int(rng.integers(a, b))
            other = chunk(qpos, j).copy()
            joints = np.ones(14, bool); joints[list(model_cfg.fs_gripper_dims)] = False
            other[:, joints] += qpos[frame, joints]-qpos[j, joints]
            other_valid = True
        pools = collections.defaultdict(list)
        for cf in steps[k]['counterfactuals']: pools[cf['kind']].append(cf['caption'])
        prompts, kinds = [steps[k]['caption']], ['step']
        for kind in KINDS:
            if pools[kind]:
                prompts.append(pools[kind][rng.integers(len(pools[kind]))]); kinds.append(kind)
        out.append(dict(frame=frame, shot=shot, step=k, prompts=prompts, kinds=kinds,
                        chunks=np.stack([chunk(qpos, frame), other]).astype(np.float32), other_valid=other_valid,
                        progress=(frame-lo)/(hi-lo), done=float(hi-frame <= model_cfg.ck_done_within),
                        train_cf=int(rng.integers(len(prompts)-1)) if len(prompts) > 1 else None))
    return out


def bootstrap(per_scene, rng, n=2000):
    """95% CI of the pooled rate hits/count, resampling scenes. per_scene: list of (hits, count)."""
    import numpy as np
    a = np.asarray([h for h, c in per_scene if c], float); b = np.asarray([c for h, c in per_scene if c], float)
    if not len(b): return None
    idx = rng.integers(len(b), size=(n, len(b)))
    rates = a[idx].sum(1)/b[idx].sum(1)
    return [float(np.quantile(rates, 0.025)), float(np.quantile(rates, 0.975))]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--data', type=Path, required=True)
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--variant', choices=tuple(eae_config.VARIANTS), required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--limit', type=int, default=0, help='at most this many scenes (smoke)')
    args = parser.parse_args()
    eae_config.prepare_imports()
    import jax
    import jax.numpy as jnp
    import numpy as np

    import eae_serve
    from openpi.models import model as _model
    from openpi.policies import policy_config
    from openpi.shared import nnx_utils

    _, cfg = eae_config.build_config(variant=args.variant, exp_name='heldout')
    model_cfg = cfg.model
    assert model_cfg.ck_queries, 'needs a step check variant'
    policy = policy_config.create_trained_policy(cfg, args.checkpoint, sample_kwargs={'num_steps': 10})
    check = nnx_utils.module_jit(policy._model.check_chunks)

    scenes = sorted(p for p in args.data.glob('*/episode*.json') if p.name.count('.') == 1)
    if args.limit: scenes = scenes[:args.limit]
    rows, started = [], time.monotonic()
    for path in scenes:
        meta = json.loads(path.read_text())
        data = dict(np.load(path.with_suffix('.npz')))
        for s in samples(meta, data, model_cfg):
            images = [data[c][s['shot']] for c in ('head', 'left', 'right')]
            state = data['qpos'][s['frame']]
            acts = [policy._input_transform(dict(eae_serve.raw_observation(images, state, s['prompts'][0]), actions=c))['actions']
                    for c in s['chunks']]
            negatives, neg_valid = perturb(acts[0], np.random.default_rng(np.random.SeedSequence([meta['seed'], s['frame'], 1])), model_cfg)
            cands = np.concatenate([np.stack(acts), negatives]).astype(np.float32)  # (C, ah, ad)
            prompts = s['prompts']+[s['prompts'][0]]*(P-len(s['prompts']))
            inputs = [policy._input_transform(eae_serve.raw_observation(images, state, p)) for p in prompts]
            inputs = jax.tree.map(lambda *x: jnp.asarray(np.stack(x)), *inputs)
            out = np.asarray(check(_model.Observation.from_dict(inputs), jnp.asarray(np.broadcast_to(cands, (P, *cands.shape)))))
            score = out[..., 0]
            true = float(score[0, 0])
            row = dict(task=meta['task'], episode=meta['episode'], frame=s['frame'], step=s['step'], prompt=s['prompts'][0],
                       true=true, progress=s['progress'], done=s['done'],
                       progress_pred=float(jax.nn.sigmoid(out[0, 0, 1])), done_logit=float(out[0, 0, 2]),
                       other=float(score[0, 1]) if s['other_valid'] else None,
                       **{k: float(score[0, 2+i]) if neg_valid[i] else None for i, k in enumerate(PERTURB)},
                       **{f'cf_{k}': None for k in KINDS})
            for i, kind in enumerate(s['kinds'][1:], 1):
                row[f'cf_{kind}'] = float(score[i, 0])
                row[f'cf_{kind}_prompt'] = s['prompts'][i]
            alts = [row[k] for k in ('other', *PERTURB) if row[k] is not None]
            if s['train_cf'] is not None: alts.append(row[f"cf_{s['kinds'][1+s['train_cf']]}"])
            row['train_acc'] = bool(all(true > a for a in alts)) if alts else None
            rows.append(row)
        print(json.dumps(dict(scene=path.stem, task=meta['task'], samples=len(rows), elapsed_s=round(time.monotonic()-started))), flush=True)

    # aggregation
    rng = np.random.default_rng(0)
    tests = {'other_acc': 'other', **{f'{k}_acc': k for k in PERTURB}, **{f'cf_{k}_acc': f'cf_{k}' for k in KINDS}}

    def summary(rs):
        out = dict(samples=len(rs), scenes=len({(r['task'], r['episode']) for r in rs}))
        by_scene = collections.defaultdict(list)
        for r in rs: by_scene[r['task'], r['episode']].append(r)

        def rate(name, hit, valid):
            per = [(sum(hit(r) for r in g if valid(r)), sum(valid(r) for r in g)) for g in by_scene.values()]
            count = sum(c for _, c in per)
            out[name] = dict(rate=sum(h for h, _ in per)/count if count else None, n=count, ci95=bootstrap(per, rng))

        for name, key in tests.items():
            rate(name, lambda r, key=key: r['true'] > r[key], lambda r, key=key: r[key] is not None)
        cf = [f'cf_{k}' for k in KINDS]
        rate('cf_all_acc', lambda r: all(r['true'] > r[k] for k in cf if r[k] is not None),
             lambda r: any(r[k] is not None for k in cf))
        rate('train_acc', lambda r: r['train_acc'], lambda r: r['train_acc'] is not None)
        rate('done_acc', lambda r: (r['done_logit'] > 0) == (r['done'] > 0.5), lambda r: True)
        out['progress_mae'] = float(np.mean([abs(r['progress_pred']-r['progress']) for r in rs])) if rs else None
        out['cf_margin_mean'] = {k: float(np.mean([r['true']-r[f'cf_{k}'] for r in rs if r[f'cf_{k}'] is not None]))
                                 for k in KINDS if any(r[f'cf_{k}'] is not None for r in rs)}
        return out

    result = dict(checkpoint=str(args.checkpoint), variant=args.variant, data=str(args.data), all=summary(rows),
                  tasks={t: summary([r for r in rows if r['task'] == t]) for t in sorted({r['task'] for r in rows})},
                  elapsed_s=time.monotonic()-started)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2)+'\n')
    args.out.with_suffix('.rows.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in rows))
    a = result['all']
    print(json.dumps({k: (v['rate'] if isinstance(v, dict) and 'rate' in v else v) for k, v in a.items()}, indent=1))


if __name__ == '__main__':
    main()
