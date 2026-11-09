"""Small CPU checks for new launch configuration and query-LR mechanics.

No model allocation, no checkpoint read, and no GPU process is started.
"""
from __future__ import annotations

import os
os.environ['JAX_PLATFORMS'] = 'cpu'
os.environ['CUDA_VISIBLE_DEVICES'] = ''

import argparse
import dataclasses
import datetime as dt
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace
import unittest.mock

import launch


def run_checks(include_muon=False):
    configs = {}
    for name, job in launch.JOBS.items():
        if job['optimizer'] == 'muon' and not include_muon:
            continue
        for stage in ('s1', 'main'):
            cfg = launch.configure(job, stage)
            configs[name, stage] = cfg
            assert cfg.seed == job['seed']
            assert cfg.batch_size == 64 and cfg.fsdp_devices == 8
            assert cfg.ema_decay == .99
            assert cfg.model.craft_fm_only
            assert not any(getattr(cfg.model, k) for k in ('ck_nce_w', 'ck_progress_w', 'ck_done_w', 'ck_pc_w'))
            assert cfg.num_train_steps == (1000 if stage == 's1' else 9000)
            assert cfg.lr_schedule.warmup_steps == 200
            assert cfg.lr_schedule.peak_lr == 2.5e-5
            assert cfg.lr_schedule.decay_steps == cfg.num_train_steps
            assert cfg.lr_schedule.decay_lr == (2.5e-5 if stage == 's1' else 1e-6)
            if job['arm'] != 'plain':
                assert cfg.model.craft_skill_queries == cfg.model.craft_state_queries == job['queries']
                assert cfg.weight_loader.base_init == (stage == 's1')
                assert cfg.weight_loader.seed == job['seed']
            if stage == 'main':
                assert cfg.weight_loader.params_path.endswith(job['name'] + '_s1/1000/params')
            assert not cfg.resume and not cfg.overwrite
            assert cfg.exp_name == job['name'] + ('_s1' if stage == 's1' else '')
    results = [dict(name='approved_recipes_and_stage_boundaries', status='PASS', stages=len(configs))]

    import flax.nnx as nnx
    import jax
    import jax.numpy as jnp
    import numpy as np
    import optax
    from openpi.training.optimizer import AdamW
    from query_optimizer import QueryLRMultiplier, is_query_path

    class Toy(nnx.Module):
        def __init__(self):
            self.craft_skill = nnx.Param(jnp.ones((4, 8)))
            self.craft_state = nnx.Param(jnp.ones((4, 8)) * 2)
            self.action = nnx.Param(jnp.ones((4, 8)) * 3)
            self.craft_skill_projection = nnx.Param(jnp.ones((4, 8)) * 4)

    params = nnx.state(Toy())
    base = AdamW().create(1e-4)
    query = QueryLRMultiplier(AdamW(), 3.).create(1e-4)
    a, b = base.init(params), query.init(params)
    max_other_diff = 0.
    max_query_diff = 0.
    for i in range(4):
        grads = jax.tree.map(lambda x: jnp.sin(x + i), params)
        updates, a = jax.jit(base.update)(grads, a, params)
        q_updates, b = jax.jit(query.update)(grads, b, params)
        for (path, u), (_, q) in zip(jax.tree_util.tree_flatten_with_path(updates)[0],
                                    jax.tree_util.tree_flatten_with_path(q_updates)[0]):
            difference = float(np.max(np.abs(np.asarray(q) - np.asarray(u) * (3. if is_query_path(path) else 1.))))
            if is_query_path(path):
                max_query_diff = max(max_query_diff, difference)
                # JIT can fuse scalar LR * 3, changing one float32 rounding.
                np.testing.assert_allclose(q, np.asarray(u) * 3.,
                                           rtol=2*np.finfo(np.float32).eps, atol=0.)
            else:
                max_other_diff = max(max_other_diff, difference)
                assert difference == 0.
        # Adam moments/count must remain bit-identical: scaling is downstream.
        for x, y in zip(jax.tree.leaves(a), jax.tree.leaves(b[0])):
            np.testing.assert_array_equal(x, y)
    assert len([p for p, _ in jax.tree_util.tree_flatten_with_path(params)[0] if is_query_path(p)]) == 2
    results.append(dict(name='query_lr_after_adam_only', status='PASS', steps=4,
                        max_query_scaling_error=max_query_diff, max_other_update_diff=max_other_diff))

    from craft_model_20261031 import CraftWeightLoader, base_model
    embedding = np.arange(48, dtype=np.float32).reshape(6, 8) / 100
    loaded = {'PaliGemma': {'llm': {'embedder': {'input_embedding': embedding}}}}
    seed_changes = []
    for n in (16, 32, 64):
        reference = dict(loaded, craft_skill=np.zeros((n, 8), np.float32), craft_state=np.zeros((n, 8), np.float32))
        outputs = []
        for seed in (42, 43):
            with unittest.mock.patch.object(base_model, 'restore_params', return_value=loaded):
                actual = CraftWeightLoader('unused', True, seed).load(reference)
            rng = np.random.default_rng(seed)
            for key in ['craft_skill', 'craft_state']:
                expected = embedding.astype(np.float64).mean(0).astype(np.float32)[None, :] + rng.normal(0, .02, (n, 8)).astype(np.float32)
                np.testing.assert_array_equal(actual[key], expected)
            with unittest.mock.patch.object(base_model, 'restore_params', return_value=actual):
                restored = CraftWeightLoader('unused', False, seed + 1).load(reference)
            np.testing.assert_array_equal(restored['craft_skill'], actual['craft_skill'])
            np.testing.assert_array_equal(restored['craft_state'], actual['craft_state'])
            outputs.append(actual['craft_skill'])
        seed_changes.append(not np.array_equal(*outputs))
    assert all(seed_changes)
    results.append(dict(name='query_initialization_and_main_preservation', status='PASS', shapes=[16, 32, 64], seeds=[42, 43]))

    for stage, trigger_steps in [('s1', [1, 1000]), ('main', [1, 4000, 7999, 9000])]:
        saved = []
        trainer = SimpleNamespace(_checkpoints=SimpleNamespace(save_state=lambda *a: saved.append(a[-1])))
        launch.install_save_schedule(trainer, stage)
        for count in trigger_steps:
            trainer._checkpoints.save_state(None, SimpleNamespace(step=count), None, count - 1)
        assert saved == ([1000] if stage == 's1' else [4000, 9000])
    for (name, stage), cfg in configs.items():
        smoke = launch.smoke_config(cfg, 50, runtime_root=launch.HERE / 'runtime')
        assert smoke.checkpoint_dir != cfg.checkpoint_dir
        assert 'smoke_checkpoints' in str(smoke.checkpoint_dir)
        assert smoke.num_train_steps == 50 and smoke.batch_size == 64
        assert smoke.weight_loader == cfg.weight_loader and smoke.optimizer == cfg.optimizer
    results.append(dict(name='checkpoints_and_smoke_isolation', status='PASS'))
    assert all(device.platform == 'cpu' for device in jax.devices())
    return results


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--include-muon', action='store_true')
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    results = run_checks(args.include_muon)
    sources = {name: hashlib.sha256((launch.HERE / name).read_bytes()).hexdigest()
               for name in ['launch.py', 'query_optimizer.py', 'check_config.py', 'serve_coverage.py']}
    report = dict(status='PASS', created_utc=dt.datetime.now(dt.timezone.utc).isoformat(),
                  checks=results, source_sha256=sources, include_muon=args.include_muon)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open('x') as f:
            json.dump(report, f, indent=2)
            f.write('\n')
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
