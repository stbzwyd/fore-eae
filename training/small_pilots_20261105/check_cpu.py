"""Focused CPU checks: sampling support, matching recipe and actual M2 flow."""
import os
os.environ.update(CUDA_VISIBLE_DEVICES='', JAX_PLATFORMS='cpu', OMP_NUM_THREADS='4', OPENBLAS_NUM_THREADS='1')
if hasattr(os, 'sched_getaffinity'):
    os.sched_setaffinity(0, set(sorted(os.sched_getaffinity(0))[:4]))
import dataclasses
import json
from pathlib import Path
import sys
from unittest import mock
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))
import launch
from frame_weights import frame_plan, prepare


def main():
    checks = []
    stages = {}
    for stage in ['s1', 'main']:
        expected = json.loads((ROOT/'training/bottleneck_s43_20261104/PLAN.json').read_text())['stages'][
            's1' if stage == 's1' else 'control']
        stages[stage] = {}
        for arm in ['m2', 'weighted']:
            cfg = launch.configure(arm, stage)
            actual = dataclasses.asdict(cfg)
            for field in ['batch_size', 'num_workers', 'ema_decay', 'num_train_steps', 'lr_schedule',
                          'optimizer', 'assets_base_dir', 'data', 'fsdp_devices']:
                # Frozen PLAN is JSON: canonicalize dataclass tuples to its
                # list representation before comparing semantic values.
                assert json.loads(json.dumps(actual[field])) == expected[field], (arm, stage, field)
            # Dataclass class differs in M2; its existing model fields do not.
            assert json.loads(json.dumps(actual['model'])) == expected['model']
            assert actual['seed'] == 42 and actual['weight_loader']['seed'] == 42
            assert actual['weight_loader']['base_init'] == (stage == 's1')
            stages[stage][arm] = {k: actual[k] for k in ['exp_name', 'seed', 'batch_size', 'num_train_steps',
                'lr_schedule', 'weight_loader', 'ema_decay', 'fsdp_devices']}
    checks.append('Both pilots match frozen small-data bottleneck recipe; only architecture or CF weights differ')
    seg = [dict(lo=0, hi=8, group='a', caption='left', kind='arm'),
           dict(lo=8, hi=16, group='a', caption='right', kind='arm'),
           dict(lo=16, hi=24, group='solo', caption='original', kind='true')]
    state = np.zeros((24, 32)); state[8:, 14:] = 10
    frames, stats = frame_plan(seg, state, horizon=3)
    assert len(frames) == 24 and stats['boosted_frames'] == 0
    state[13:16, 0] = .03  # first differing next-state target is action index4
    frames, stats = frame_plan(seg, state, horizon=3)
    counts = np.bincount(frames, minlength=24)
    assert np.all(counts[[2,3,4,10,11,12]] == 2)
    assert np.all(counts[16:] == 1) and counts.min() == 1 and counts.max() == 2
    state[8,0] = .5
    _, rejected = frame_plan(seg, state, horizon=3)
    assert rejected['boosted_frames'] == 0 and rejected['rejected_start_pairs'] == 2
    checks.append('Only executed14D matched-start divergence weights anchors; padding cannot trigger weighting')
    stats = prepare()
    assert stats['raw_frames'] == 82800 and stats['all_frames_retained'] and stats['boosted_frames'] > 0
    checks.append('Real CF pack: all82800 frames retained, standard/CF mixture unchanged at75/25')

    import jax
    import jax.numpy as jnp
    import flax.nnx as nnx
    from flax import traverse_util
    import pilot_model as model
    sys.path.insert(0, str(ROOT/'tests'))
    import t_craft_model_20261031 as tiny
    class Toy(model.CompressionOnlyPi0):
        def __init__(self):
            tiny.tiny.Policy.__init__(self)
            self.craft_config = model.CompressionOnlyConfig(pi05=True, action_dim=4,
                action_horizon=3, max_token_len=4, craft_fm_only=True, craft_aux_samples=1)
            self.craft_skill = nnx.Param(jnp.sin(jnp.arange(512).reshape(32,16))*.02)
            self.craft_state = nnx.Param(jnp.cos(jnp.arange(512).reshape(32,16))*.02)
        embed_prefix = tiny.tiny.Policy.embed_prefix
    policy, obs = Toy(), tiny.observation()
    calls = []
    original = Toy._query_kv
    def record(self, obs, queries, **kwargs):
        calls.append((queries.shape[0], kwargs.get('text')))
        return original(self, obs, queries, **kwargs)
    with mock.patch.object(model, 'preprocess', lambda o,rng=None,train=False:o):
        with mock.patch.object(Toy, '_query_kv', record):
            _, a, b, _ = policy._prepare(obs)
        assert calls == [(64, True)]
        _, aa, bb, _ = policy._prepare(obs.replace(tokenized_prompt=obs.tokenized_prompt+3))
        diffs = [tiny.maximum(a, aa), tiny.maximum(b, bb)]
        assert min(diffs) > 0
        assert all(x.shape[2] == 32 for x in jax.tree.leaves(a)+jax.tree.leaves(b))
        action = jnp.linspace(-.1,.2,12).reshape(1,3,4)
        grad = nnx.grad(lambda p: jnp.mean(p.compute_loss(jax.random.key(7), obs, action)))(policy)
        flat = traverse_util.flatten_dict(grad.to_pure_dict(), sep='/')
        norms = {k: float(jnp.linalg.norm(flat[k])) for k in ['craft_skill', 'craft_state']}
        assert min(norms.values()) > 0 and all(np.isfinite(np.asarray(v)).all() for v in flat.values())
    checks.append('Real tiny Gemma M2: one64-query encoding, instruction reaches both halves, FM gradients finite to both')
    result = dict(status='PASS', checks=checks, gpu_started=False,
        m2_instruction_cache_diffs=diffs, m2_query_gradient_norms=norms,
        frame_weights={k:v for k,v in stats.items() if k!='windows'}, recipes=stages)
    (HERE/'CPU_CHECK.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result,indent=2))


if __name__ == '__main__':
    main()
