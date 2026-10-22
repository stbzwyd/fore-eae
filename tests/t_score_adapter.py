#!/usr/bin/env python3
"""CPU contract test for op=score; no checkpoint, server, or GPU allocation.

JAX_PLATFORMS=cpu <openpi-fore-v2 python> tests/t_score_adapter.py
Checks physical-to-model transforms, prompt forwarding, result semantics, and old ops.
Numerical agreement with held-out checkpoint scores requires separate GPU validation.
"""
import os
from pathlib import Path
import sys
from types import SimpleNamespace

os.environ['JAX_PLATFORMS'] = 'cpu'
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'eval'))

import numpy as np

from eae_serve import EaeAdapter


def main():
    state = np.arange(14, dtype=np.float32)
    images = [np.zeros((2, 3, 3), np.uint8) for _ in range(3)]
    actions = np.arange(2 * 50 * 14, dtype=np.float32).reshape(2, 50, 14) / 100
    original = actions.copy()
    transformed_prompts = []
    sampled = []
    scored = []
    logits = np.array([[-2., 0., 2.], [3., -2., 0.]], np.float32)

    def transform(raw):
        transformed_prompts.append(raw['prompt'])
        np.testing.assert_array_equal(raw['state'], state)
        assert set(raw['images']) == {'cam_high', 'cam_left_wrist', 'cam_right_wrist'}
        # Deliberately non-identity: physical actions must never reach check_chunks directly.
        model_actions = np.zeros((50, 32), np.float32)
        model_actions[:, :14] = (raw['actions'] - state) / 2
        return dict(actions=model_actions)

    def score(observation, chunks):
        assert observation == 'observation'
        chunks = np.asarray(chunks)
        assert chunks.shape == (1, 2, 50, 32)
        np.testing.assert_allclose(chunks[0, :, :, :14], (actions - state) / 2)
        np.testing.assert_array_equal(chunks[..., 14:], 0)
        scored.append(True)
        return logits[None]

    def sample(*args, **kwargs):
        sampled.append(True)
        return np.zeros((1, 50, 32), np.float32)

    adapter = object.__new__(EaeAdapter)
    adapter.model = SimpleNamespace(ck_queries=4)
    adapter.policy = SimpleNamespace(_input_transform=transform,
                                    _output_transform=lambda out: dict(actions=out['actions'][:, :14]))
    adapter._observation = lambda image, qpos, lang: (dict(state=state[None]), 'observation')
    adapter.score_chunks = score
    adapter.sample = sample
    adapter.sample_check = lambda obs, noise: (np.zeros((1, len(noise[0]), 50, 32), np.float32),
                                             np.broadcast_to(logits[:1], (1, len(noise[0]), 3)))
    adapter.rng = None
    adapter.foresight = False

    result = adapter.predict_action(images, state, 'use the other hand', op='score', actions=actions)
    expected = logits.copy()
    expected[:, 1:] = 1 / (1 + np.exp(-expected[:, 1:]))
    np.testing.assert_allclose(result['check'], expected, atol=1e-7)
    np.testing.assert_array_equal(actions, original)
    assert result['check'].dtype == np.float32
    assert result['wall_s'] >= 0
    assert transformed_prompts == ['use the other hand'] * 2
    assert scored == [True] and not sampled

    for invalid in (None, np.empty((0, 50, 14)), np.zeros((50, 14)),
                    np.zeros((2, 49, 14)), np.full((2, 50, 14), np.nan)):
        try:
            adapter.predict_action(images, state, 'step', op='score', actions=invalid)
        except ValueError:
            pass
        else:
            raise AssertionError('invalid action input was accepted')
    adapter.model.ck_queries = 0
    try:
        adapter.predict_action(images, state, 'step', op='score', actions=actions)
    except ValueError as exc:
        assert 'check tokens' in str(exc)
    else:
        raise AssertionError('model without check tokens was accepted')

    # Positional noise and the old infer/check response formats are preserved.
    infer = adapter.predict_action(images, state, 'step', np.zeros((50, 32), np.float32))
    assert infer['actions'].shape == (50, 14) and len(infer['noise_sha256']) == 64
    check = adapter.predict_action(images, state, 'step', np.zeros((2, 50, 32), np.float32), 'check')
    assert check['actions'].shape == (2, 50, 14) and check['check'].shape == (2, 3)
    print('PASS: score physical transform, prompt, logits, validation, and infer/check compatibility')


if __name__ == '__main__':
    main()
