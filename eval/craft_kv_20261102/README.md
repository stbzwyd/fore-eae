# CRAFT K/V diagnostic preparation

This is an independent callable diagnostic, not a trainer, scheduler, or new
acceptance gate. It does not load weights, start GPU processes, or modify the
frozen CRAFT code. A caller must separately obtain resource authorization/locks.
The current H20 4000-step dev evaluation retains priority.

`diagnostic.py` supports one model/checkpoint, identical observation/state, and
two tokenized instructions with identical masks/valid lengths. It rejects unequal
query/action RoPE positions. It does **not** exchange caches across checkpoints.
All-layer replacement is a numerical endpoint control. The skill/state 2x2 is a
wiring/isolation control, not independent evidence of causation: state A and B
are identical by design. Single-layer/group patches and reversions measure
decoder sensitivity, but hybrid caches may be off-distribution.

```python
pair = prepare_pair(model, obs_a, obs_b, checkpoint_identity=checkpoint_sha)
velocities = velocity_cases(model, pair, same_x_t, same_t, layer_groups=[(0,), (1,)])
actions = sample_cases(model, pair, same_noise, num_steps=10, layer_groups=[(0,), (1,)])
report = summarize(pair, actions, time_mask=common_step_mask, sampled_actions=True)
```

The model must already be in inference mode and observations must already use
the current checkpoint's preprocessing/tokenization. The probe calls the model's
actual `_prepare` and `_velocity`. Its two Euler-step CPU test compares against
native `sample_actions`; real-weight integration/rollout remains untested.

K/V distance only measures numerical variation. Actions are measured in the
first 14 executed normalized/delta coordinates, on the supplied common step
support. No expert alignment is reported without an `ExpertPair` whose caller
has verified the same start state, coordinate convention, and provenance. Zero
reference or predicted differences produce `cosine: null`, never a zero score.
The caller should retain raw row IDs, prompt text/token IDs, seed, noise, mask,
checkpoint/source hashes and all interventions when building a real run.

Flow uses `x_t = t*noise + (1-t)*action` and integrates from 1 to 0. Therefore
`v_B-v_A` has the opposite local action direction; the single-step clean estimate
is `x_t - t*v`. This module deliberately reports expert direction alignment only
for full sampled action differences, not teacher-forced velocity differences.
Even sampled alignment is not a substitute for rollout command-following.

CPU checks:

```bash
PY=/data/yandong.wang/workspace/shared/envs/openpi-fore-v2/bin/python
PYTHONDONTWRITEBYTECODE=1 "$PY" test_diagnostic.py
PYTHONDONTWRITEBYTECODE=1 "$PY" test_tiny_real_model.py UNUSED_RECEIPT_PATH.json
```

`test_diagnostic.py` is a NumPy toy decoder contract, explicitly not model
evidence. `test_tiny_real_model.py` uses the existing two-layer actual Gemma
fixture with synthetic inputs and nonzero attention gates. Neither uses trained
weights or proves language semantics. Test receipt filenames are exclusive-create
so prior failures cannot be overwritten.

Prepared on 2026-11-02: the six NumPy contracts pass; actual small-Gemma CPU
sampling matches the native implementation within 4.77e-7, and state/text
isolation and all-layer endpoint controls pass. See `PREPARATION.json` and
`cpu_tiny_attempt2.json`. The first attempt's NumPy/JAX timestep type mismatch
is retained in `cpu_tiny_attempt1.json`; it was fixed by preserving the cache's
array backend, without disabling the real model's runtime type checks.
