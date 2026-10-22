#!/usr/bin/env python3
"""Precompute frozen base-SigLIP mean-pooled features for every frame/camera of the RoboTwin training set.

Images go through exactly the training transforms (repack, AlohaInputs, resize-with-pad 224) and the same
uint8 -> [-1, 1] conversion as Observation.from_dict; the encoder is PaliGemma.img of the pi05 *base* weights.

  coordinator: python precompute_fs.py --init           (allocates features.npy, episode_end.npy)
  workers:     python precompute_fs.py --shard g --num-shards 8   (one per GPU)
  finalize:    python precompute_fs.py --finalize        (verifies coverage, writes delta_stats.npz)
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parent))
import eae_config  # noqa: E402

OUT = eae_config.FEATURES
CAMERAS = ("base_0_rgb", "left_wrist_0_rgb", "right_wrist_0_rgb")
DIM = 2048


def dataset_meta():
    import lerobot.common.datasets.lerobot_dataset as lerobot_dataset

    return lerobot_dataset.LeRobotDatasetMetadata(eae_config.REPO_ID)


def init():
    import numpy as np

    meta = dataset_meta()
    lengths = [meta.episodes[i]["length"] for i in range(meta.total_episodes)]
    total = int(sum(lengths))
    assert total == meta.total_frames, (total, meta.total_frames)
    ends = np.cumsum(lengths) - 1
    episode_end = np.repeat(ends, lengths).astype(np.int64)
    OUT.mkdir(parents=True, exist_ok=True)
    np.save(OUT / "episode_end.npy", episode_end)
    np.lib.format.open_memmap(OUT / "features.npy", mode="w+", dtype=np.float16, shape=(total, len(CAMERAS), DIM))
    (OUT / "init.json").write_text(json.dumps({"frames": total, "episodes": len(lengths), "time": time.time()}))
    print("frames", total)


class ImageDataset:
    def __init__(self, start, stop):
        import lerobot.common.datasets.lerobot_dataset as lerobot_dataset
        from openpi.training import data_loader
        import openpi.transforms as _transforms

        _, cfg = eae_config.build_config(variant="base", exp_name="precompute")
        data_config = cfg.data.create(cfg.assets_dirs, cfg.model)
        raw = lerobot_dataset.LeRobotDataset(eae_config.REPO_ID)
        self.raw = data_loader.TransformedDataset(raw, [_transforms.PromptFromLeRobotTask(dataset_meta().tasks)])
        self.transform = _transforms.compose([
            *data_config.repack_transforms.inputs,
            *data_config.data_transforms.inputs,
            _transforms.Normalize(data_config.norm_stats, use_quantiles=data_config.use_quantile_norm),
            *data_config.model_transforms.inputs,
        ])
        self.start, self.stop = start, stop

    def __len__(self):
        return self.stop - self.start

    def __getitem__(self, i):
        import numpy as np

        item = self.raw[self.start + i]
        # no delta_timestamps here: give the single action a chunk axis so the action transforms apply unchanged
        out = self.transform({**item, "action": item["action"][None]})
        return {"index": np.int64(item["index"]), **{k: np.asarray(out["image"][k]) for k in CAMERAS}}


def collate(items):
    import numpy as np

    return {k: np.stack([x[k] for x in items]) for k in items[0]}


def work(shard, num_shards, batch_size, workers):
    import jax
    import jax.numpy as jnp
    import flax.nnx as nnx
    import numpy as np
    import torch

    from openpi.models import model as _model

    total = json.loads((OUT / "init.json").read_text())["frames"]
    bounds = np.linspace(0, total, num_shards + 1).astype(int)
    start, stop = int(bounds[shard]), int(bounds[shard + 1])
    done_path = OUT / f"shard{shard}.json"
    progress_path = OUT / f"shard{shard}.progress"
    resume = int(progress_path.read_text()) if progress_path.exists() else start
    if done_path.exists():
        return
    # Fork the loader workers before JAX initialises a GPU backend (spawned workers start serially, ~2 min each).
    loader = torch.utils.data.DataLoader(
        ImageDataset(resume, stop), batch_size=batch_size, num_workers=workers, collate_fn=collate,
        shuffle=False, drop_last=False, multiprocessing_context="fork", persistent_workers=False,
        prefetch_factor=4,
    )
    batches = iter(loader)
    _, cfg = eae_config.build_config(variant="base", exp_name="precompute")
    params = _model.restore_params(cfg.weight_loader.params_path, restore_type=np.ndarray)
    model = cfg.model.load(params)
    del params
    img = model.PaliGemma.img
    graphdef, state = nnx.split(img)
    state = jax.device_put(state)
    del model

    @jax.jit
    def encode(state, images):
        module = nnx.merge(graphdef, state)
        tokens, _ = module(images, train=False)
        return jnp.mean(tokens.astype(jnp.float32), axis=1)

    features = np.load(OUT / "features.npy", mmap_mode="r+")
    began, seen = time.time(), 0
    for batch in batches:
        index = batch["index"]
        expected = np.arange(resume + seen, resume + seen + len(index))
        assert np.array_equal(index, expected), (index[:3], expected[:3])
        out = []
        for key in CAMERAS:
            images = batch[key].astype(np.float32) / 255.0 * 2.0 - 1.0
            out.append(np.asarray(encode(state, jnp.asarray(images))))
        features[index] = np.stack(out, axis=1).astype(np.float16)
        seen += len(index)
        if seen % (batch_size * 20) < batch_size:
            features.flush()
            progress_path.write_text(str(resume + seen))
            rate = seen / (time.time() - began)
            print(json.dumps({"shard": shard, "frame": resume + seen, "stop": stop, "fps": round(rate, 1),
                              "eta_min": round((stop - resume - seen) / rate / 60, 1)}), flush=True)
    features.flush()
    progress_path.write_text(str(stop))
    done_path.write_text(json.dumps({"start": start, "stop": stop, "time": time.time()}))


def finalize(num_shards, samples):
    import numpy as np

    for shard in range(num_shards):
        assert (OUT / f"shard{shard}.json").exists(), f"shard {shard} incomplete"
    features = np.load(OUT / "features.npy", mmap_mode="r")
    episode_end = np.load(OUT / "episode_end.npy")
    norms = np.linalg.norm(features[:: 997].astype(np.float32), axis=-1)
    assert np.all(norms > 0), "unwritten rows detected"
    rng = np.random.default_rng(0)
    frames = np.sort(rng.choice(len(features), size=samples, replace=False))
    base = features[frames].astype(np.float32)
    offsets = np.asarray(eae_config.OFFSETS)
    mean, std, count = [], [], []
    for k in offsets:
        valid = frames + k <= episode_end[frames]
        delta = features[frames[valid] + k].astype(np.float32) - base[valid]
        mean.append(delta.mean(axis=0))
        std.append(np.maximum(delta.std(axis=0), 1e-3))
        count.append(int(valid.sum()))
    np.savez(OUT / "delta_stats.npz", offsets=offsets, mean=np.stack(mean), std=np.stack(std))
    summary = {
        "frames": len(features), "samples": samples, "valid_per_offset": count,
        "feature_norm_mean": float(norms.mean()),
        "delta_std_mean_per_offset": [float(s.mean()) for s in std],
        "time": time.time(),
    }
    (OUT / "complete.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--init", action="store_true")
    parser.add_argument("--finalize", action="store_true")
    parser.add_argument("--shard", type=int)
    parser.add_argument("--num-shards", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--workers", type=int, default=11)
    parser.add_argument("--samples", type=int, default=60_000)
    args = parser.parse_args()
    eae_config.prepare_imports()
    if args.init:
        init()
    elif args.finalize:
        finalize(args.num_shards, args.samples)
    else:
        work(args.shard, args.num_shards, args.batch_size, args.workers)


if __name__ == "__main__":
    main()
