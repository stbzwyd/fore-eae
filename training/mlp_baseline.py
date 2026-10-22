#!/usr/bin/env python3
"""Bolt-on foresight baseline: an external MLP (z_t, action chunk) -> standardized Δz at the EAE offsets.

Same targets (frozen base-SigLIP mean-pooled features), offsets, negatives and loss weights as EAE, but no
access to the policy's internal representation. Trained on one GPU from the precomputed features.

  python mlp_baseline.py --steps 20000 --out ../checkpoints/mlp_baseline_s42
"""
import argparse
import json
from pathlib import Path
import sys
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
import eae_config  # noqa: E402

ARM = np.r_[0:6, 7:13]
GRIPPER = [6, 13]
H = 50


def relative_chunk(chunk, state, scale):
    """Absolute (…, 50, 14) targets -> arm deltas to the current state, absolute grippers, per-dim scaled."""
    out = chunk.copy()
    out[..., ARM] -= state[..., None, ARM]
    return out / scale


class ForesightMLP(nn.Module):
    def __init__(self, k, cams=3, dim=2048, width=2048):
        super().__init__()
        self.k, self.cams, self.dim = k, cams, dim
        self.z_in = nn.Linear(cams*dim, width)
        self.a_in = nn.Linear(H*14, width)
        self.body = nn.Sequential(nn.GELU(), nn.Linear(2*width, width), nn.GELU(), nn.Linear(width, width), nn.GELU())
        self.out = nn.Linear(width, k*cams*dim)

    def forward(self, z, chunk):
        h = torch.cat([self.z_in(z.flatten(1)), self.a_in(chunk.flatten(1))], -1)
        return self.out(self.body(h)).view(-1, self.k, self.cams, self.dim)


def negatives(chunks, rng):
    """freeze / stretch / gripper_hold, as Pi0._fs_negatives, on absolute chunks (b, 50, 14)."""
    b = len(chunks); steps = np.arange(H)
    stop = rng.integers(5, 26, size=b)
    freeze = chunks[np.arange(b)[:, None], np.minimum(steps[None], stop[:, None])]
    stretch = chunks[:, steps//2]
    hold = chunks.copy(); hold[:, :, GRIPPER] = chunks[:, :1, GRIPPER]
    return np.stack([freeze, stretch, hold])


class Data:
    def __init__(self, features_dir):
        self.f = np.load(features_dir/'features.npy', mmap_mode='r')
        self.end = np.load(features_dir/'episode_end.npy')
        stats = np.load(features_dir/'delta_stats.npz')
        self.offsets = stats['offsets']; self.mean, self.std = stats['mean'], stats['std']
        low = np.load(eae_config.FEATURES/'lowdim.npz')
        self.state, self.action, self.episode = low['state'], low['action'], low['episode']
        rel = []
        for t in np.random.default_rng(0).choice(len(self.state), 20000, replace=False):
            idx = np.minimum(t+np.arange(H), self.end[t])
            rel.append(relative_chunk(self.action[idx], self.state[t], 1.0))
        self.scale = np.maximum(np.concatenate(rel).std(0), 1e-3).astype(np.float32)

    def chunk(self, t):
        return self.action[np.minimum(t[:, None]+np.arange(H)[None], self.end[t][:, None])]

    def batch(self, t, rng):
        z0 = self.f[t].astype(np.float32)
        target = np.zeros((len(t), len(self.offsets), 3, 2048), np.float32)
        valid = np.zeros((len(t), len(self.offsets)), np.float32)
        for i, k in enumerate(self.offsets):
            ok = t+k <= self.end[t]
            target[:, i] = (self.f[np.minimum(t+k, self.end[t])].astype(np.float32) - z0 - self.mean[i]) / self.std[i]
            valid[:, i] = ok
        chunks = self.chunk(t)
        cands = np.concatenate([chunks[None], negatives(chunks, rng)])
        rel = relative_chunk(cands, self.state[t][None], self.scale)
        change = np.mean(np.square(rel - rel[:, :, :1]), axis=(-1, -2))
        neg_valid = change[1:] > 1e-3
        return z0, rel.astype(np.float32), target, valid, neg_valid


def loss_fn(model, z0, rel, target, valid, neg_valid, reg_w=0.1, nce_w=0.1, temp=0.1):
    n = rel.shape[0]
    pred = model(z0.repeat(n, 1, 1), rel.flatten(0, 1)).view(n, *target.shape)
    err = torch.mean(torch.square(pred - target[None]), dim=(-1, -2))          # (n, b, K)
    err = torch.sum(err * valid[None], -1) / torch.clamp(valid.sum(-1), min=1)  # (n, b)
    has = valid.sum(-1) > 0
    reg = torch.sum(err[0]*has) / torch.clamp(has.sum(), min=1)
    logits = -err.T / temp
    mask = torch.cat([torch.ones_like(neg_valid[:1]), neg_valid]).T
    logits = torch.where(mask, logits, torch.full_like(logits, -1e9))
    use = has & neg_valid.any(0)
    nce = torch.sum(F.cross_entropy(logits, torch.zeros(len(logits), dtype=torch.long, device=logits.device), reduction='none')*use) / torch.clamp(use.sum(), min=1)
    acc = torch.sum(((err[0][None] < torch.where(neg_valid, err[1:], torch.inf)).all(0))*use) / torch.clamp(use.sum(), min=1)
    return reg_w*reg + nce_w*nce, dict(reg=reg.item(), nce=nce.item(), acc=acc.item())


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--steps', type=int, default=20000)
    parser.add_argument('--batch', type=int, default=256)
    parser.add_argument('--lr', type=float, default=3e-4)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--agnostic', action='store_true', help='zero the chunk input (scene-only predictor; NCE is then uninformative)')
    parser.add_argument('--holdout-mod', type=int, default=0, help='hold out episodes with index %% N == 0 (0: train on all)')
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    data = Data(eae_config.features_dir())
    torch.manual_seed(args.seed); rng = np.random.default_rng(args.seed)
    frames = np.arange(len(data.end))
    if args.holdout_mod:
        held = data.episode % args.holdout_mod == 0
        val_t = np.random.default_rng(1).choice(frames[held], 4096, replace=False)
        frames = frames[~held]

    def validate():
        val_rng, sums = np.random.default_rng(2), {}
        with torch.no_grad():
            for i in range(0, len(val_t), 512):
                tensors = [torch.from_numpy(np.ascontiguousarray(x)).cuda() for x in data.batch(val_t[i:i+512], val_rng)]
                if args.agnostic: tensors[1] = torch.zeros_like(tensors[1])
                _, m = loss_fn(model, *tensors)
                for key, value in m.items(): sums[key] = sums.get(key, 0.0) + value/(len(val_t)//512)
        return {f'val_{k}': v for k, v in sums.items()}

    model = ForesightMLP(len(data.offsets)).cuda()
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=args.lr, total_steps=args.steps, pct_start=0.05)
    began, log = time.time(), []
    for step in range(args.steps):
        t = frames[rng.integers(0, len(frames), size=args.batch)]
        tensors = [torch.from_numpy(np.ascontiguousarray(x)).cuda() for x in data.batch(t, rng)]
        if args.agnostic: tensors[1] = torch.zeros_like(tensors[1])
        loss, m = loss_fn(model, *tensors)
        opt.zero_grad(set_to_none=True); loss.backward(); opt.step(); sched.step()
        if step % 100 == 0 or step == args.steps-1:
            log.append(dict(step=step, loss=loss.item(), **m, elapsed_s=time.time()-began))
            if args.holdout_mod and (step % 1000 == 0 or step == args.steps-1):
                log[-1].update(validate())
            print(json.dumps(log[-1]), flush=True)
    torch.save(dict(model=model.state_dict(), scale=data.scale, offsets=data.offsets.tolist(), args=vars(args) | {'out': str(args.out)}),
               args.out/'mlp.pt')
    (args.out/'train_log.json').write_text(json.dumps(log))


if __name__ == '__main__':
    main()
