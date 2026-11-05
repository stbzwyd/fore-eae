"""CPU-only S checks: real tokenizer boundaries and tiny Gemma execution."""
import os
os.environ.update(CUDA_VISIBLE_DEVICES='', JAX_PLATFORMS='cpu', OMP_NUM_THREADS='4', OPENBLAS_NUM_THREADS='1')
if hasattr(os, 'sched_getaffinity'):
    os.sched_setaffinity(0, set(sorted(os.sched_getaffinity(0))[:4]))
import dataclasses
import datetime as dt
import hashlib
import json
from pathlib import Path
import sys
from unittest import mock

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT/'training'))
import eae_config
eae_config.prepare_imports()
sys.path.insert(0, str(ROOT/'tests'))
import t_craft_model_20261031 as tiny
import seponly_model as model
import flax.nnx as nnx
from flax import traverse_util
import jax
import jax.numpy as jnp
import numpy as np
from openpi.models import tokenizer, pi0
from openpi import transforms


def main():
    checks = []
    tok = tokenizer.PaligemmaTokenizer(200)
    transform = transforms.TokenizePrompt(tok, discrete_state_input=True)
    annotate = model.InstructionBoundary(transform)
    spans = []
    state = np.linspace(-.8, .8, 14, dtype=np.float32)
    for prompt in ['grasp the red block with the left arm', 'push_block\nwith right arm', '',
                   'Task: grasp the cube, State: is text inside this instruction', '拿起蓝色方块']:
        item = {'prompt': prompt, 'state': state}
        encoded = annotate(dict(item))
        native = transform(dict(item))
        actual = transform(encoded)
        np.testing.assert_array_equal(actual['tokenized_prompt'], native['tokenized_prompt'])
        np.testing.assert_array_equal(actual['tokenized_prompt_mask'], native['tokenized_prompt_mask'])
        assert not np.any(actual['sep_instruction_mask'] & ~actual['tokenized_prompt_mask'])
        assert bool(actual['sep_instruction_mask'].any()) == bool(prompt)
        spans.append({'prompt': prompt, 'selected_tokens': int(actual['sep_instruction_mask'].sum())})
    checks.append('Real SentencePiece offsets preserve original IDs, exclude state/template/padding, handle empty/Unicode/delimiter text')

    # Shape-only production 3B construction verifies that S creates exactly
    # the native parameter tree; it allocates no production-sized arrays.
    cfg = model.SeparationOnlyConfig(pi05=True, craft_fm_only=True, ck_queries=4)
    shape_s = nnx.eval_shape(cfg.create, jax.random.key(1))
    shape_p = nnx.eval_shape(lambda rng: pi0.Pi0(cfg, rngs=nnx.Rngs(rng)), jax.random.key(1))
    sflat = traverse_util.flatten_dict(nnx.state(shape_s, nnx.Param).to_pure_dict(), sep='/')
    pflat = traverse_util.flatten_dict(nnx.state(shape_p, nnx.Param).to_pure_dict(), sep='/')
    assert set(sflat) == set(pflat)
    assert all(sflat[k].shape == pflat[k].shape for k in pflat)
    assert not any(k.startswith(('craft_skill', 'craft_state')) for k in sflat)
    checks.append('Production 3B shape tree exactly equals native Pi0: zero new parameters, no query leaves')

    class Toy(model.SeparationOnlyPi0):
        __init__ = tiny.tiny.Policy.__init__
        embed_prefix = tiny.tiny.Policy.embed_prefix
        embed_suffix = tiny.tiny.Policy.embed_suffix

    policy = Toy()
    base = tiny.observation()
    obs = model.SeparationObservation(**{f.name: getattr(base, f.name) for f in dataclasses.fields(base)},
        sep_instruction_mask=jnp.array([[0, 1, 1, 0]], bool))
    tiny.m.install_observation_adapter()
    model.install_observation_adapter()
    converted = model.base_model.Observation.from_dict(obs.to_dict())
    assert isinstance(converted, model.SeparationObservation)
    np.testing.assert_array_equal(converted.sep_instruction_mask, obs.sep_instruction_mask)
    np.testing.assert_array_equal(converted.craft_state_tokenized_prompt, obs.craft_state_tokenized_prompt)
    checks.append('Native CRAFT then S observation conversion retains state-only tokens and exact instruction mask')
    with mock.patch.object(model, 'preprocess', lambda o, rng=None, train=False: o):
        state_kv, inst_kv, smask, imask, pos = policy._separated_branches(obs)
        changed = obs.replace(tokenized_prompt=obs.tokenized_prompt.at[:, 1].add(4))
        new_state, new_inst, _, _, _ = policy._separated_branches(changed)
        state_diff = tiny.maximum(state_kv, new_state)
        inst_diff = tiny.maximum(inst_kv, new_inst)
        assert state_diff == 0 and inst_diff > 0
        assert all(np.all(np.asarray(v)[:, :, ~np.asarray(imask)[0]] == 0) for v in jax.tree.leaves(inst_kv))
        state_long = obs.replace(craft_state_tokenized_prompt_mask=jnp.ones((1, 4), bool))
        _, _, _, _, long_pos = policy._separated_branches(state_long)
        assert int(long_pos[0]) == 6 and int(pos[0]) == 5
        checks.append('Real tiny dual-expert Gemma: changed instruction leaves state KV bitwise unchanged and changes instruction KV; RoPE follows longer prefix')
        o, cache, mask, position = policy._prepare(obs)
        action = jnp.linspace(-.1, .2, 12).reshape(1, 3, 4)
        velocity = policy._velocity(o, cache, mask, action, jnp.array([.4]), position)
        poisoned = jax.tree.map(lambda x: jnp.where(mask[None, :, :, None, None], x, 900.), cache)
        np.testing.assert_array_equal(velocity, policy._velocity(o, poisoned, mask, action, jnp.array([.4]), position))
        grad = nnx.grad(lambda p: jnp.mean(p.compute_loss(jax.random.key(7), obs, action)))(policy)
        assert all(np.isfinite(np.asarray(x)).all() for x in jax.tree.leaves(grad))
        sampled = policy.sample_actions(jax.random.key(4), obs, noise=action, num_steps=3)
        checked, scores = policy.sample_and_check(obs, action[:, None], num_steps=3)
        np.testing.assert_array_equal(sampled, checked[:, 0])
        assert np.isfinite(sampled).all() and not np.any(scores)
        checks.append('Masked KV cannot affect real action output; FM gradients finite; sampling and first-candidate API identical')

    result = dict(status='PASS', utc=dt.datetime.now(dt.timezone.utc).isoformat(), checks=checks,
        tokenizer_cases=spans, parameter_leaves=len(sflat), new_parameters=0,
        state_instruction_change_max_abs=state_diff, instruction_change_max_abs=inst_diff,
        gpu_smoke='PENDING', speed='PENDING_REAL_GPU_STEPS', gpu_started=False,
        sources={n: hashlib.sha256((HERE/n).read_bytes()).hexdigest() for n in ['seponly_model.py', 'check_s_cpu.py']})
    text = json.dumps(result, indent=2)+'\n'
    temp = HERE/'S_CPU_CHECK.json.tmp'
    temp.write_text(text)
    temp.replace(HERE/'S_CPU_CHECK.json')
    ready = dict(status='CPU_READY_FOR_AUTHORIZED_SMOKE', utc=result['utc'], new_parameters=0,
        cpu_check_sha256=hashlib.sha256(text.encode()).hexdigest(),
        model_sha256=result['sources']['seponly_model.py'], gpu_smoke='PENDING')
    temp = HERE/'S_READY.json.tmp'
    temp.write_text(json.dumps(ready, indent=2)+'\n')
    temp.replace(HERE/'S_READY.json')
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
