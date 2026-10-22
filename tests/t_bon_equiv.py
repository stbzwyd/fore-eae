#!/usr/bin/env python3
"""B1: is a bon candidate with the official noise the B0 chunk? (E1 bon4 candidate 0 differed from B0 by up to 0.08 rad
on the first chunk of the same scene.)

  W  weights : every non-check parameter of checkA equals B0's in its stored dtype (openpi train.py keeps frozen
               params as bf16); 2026-10-21: checkA_5k failed it (SigLIP MlpBlock_0 trained, freeze regex bug).
  P1 infer   : checkA `infer` == B0 `infer` (same observation and noise; bf16 vs fp32 weights).
  P2 n=1     : checkA `check` with one candidate == checkA `infer`.
  P3 n=4     : candidate 0 of a 4-candidate `check` == the n=1 candidate.

  python t_bon_equiv.py [checkpoint [variant]]   (default checkA_5k check; any Stage A variant)
Observation: the first B0 state of a recorded beat_block_hammer episode, seeded random images.
"""
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
RUN = HERE.parent
sys.path.insert(0, str(RUN/'eval'))
sys.path.insert(0, str(RUN/'training'))
import eae_config  # noqa: E402

eae_config.prepare_imports()
import flax.traverse_util  # noqa: E402
import ml_dtypes  # noqa: E402
import numpy as np  # noqa: E402

import eae_run  # noqa: E402
import eae_serve  # noqa: E402
from openpi.models import model as _model  # noqa: E402
from openpi.policies import policy_config  # noqa: E402

B0 = RUN.parents[0]/'20261019_pi05_control_confirmation/checkpoints/pi05_aloha_full_base/robotwin2_clean50x50_seed42_50k/30000'
CK = Path(sys.argv[1]).resolve() if len(sys.argv) > 1 else RUN/'checkpoints/pi05_aloha_full_base/checkA_5k/5000'
VARIANT = sys.argv[2] if len(sys.argv) > 2 else 'check'
results = {}


def check(name, ok, **info):
    results[name] = dict(passed=bool(ok), checkpoint=str(CK), **info)
    print(name, 'PASS' if ok else 'FAIL', info, flush=True)


def adapter(variant, checkpoint):
    _, cfg = eae_config.build_config(variant=variant, exp_name='t')
    return eae_serve.EaeAdapter(policy_config.create_trained_policy(cfg, checkpoint, sample_kwargs={'num_steps': 10}), None, False)


def main():
    flat = {}
    for name, path in (('b0', B0), ('ck', CK)):
        flat[name] = flax.traverse_util.flatten_dict(_model.restore_params(path/'params', restore_type=np.ndarray))
    shared = [k for k in flat['b0'] if k in flat['ck']]
    cast = lambda b0, ck: b0.astype(ml_dtypes.bfloat16) if ck.dtype == ml_dtypes.bfloat16 else b0
    diff = {'/'.join(map(str, k)): float(np.abs(cast(flat['b0'][k], flat['ck'][k]).astype(np.float32)-flat['ck'][k].astype(np.float32)).max())
            for k in shared}
    changed = {k: v for k, v in diff.items() if v > 0}
    check('W', not changed, shared=len(shared), only_ck=sorted('/'.join(map(str, k)) for k in flat['ck'] if k not in flat['b0']),
          changed=len(changed), worst=sorted(changed.items(), key=lambda kv: -kv[1])[:10])
    del flat

    scene = eae_run.scenes(['beat_block_hammer'], [0])[0]
    trace = np.load(RUN/'eval/results/e1_b0_exec25_dev1/beat_block_hammer/episode000/physical_trajectory.npz')
    state = trace['command_policy_state'][0]
    rng = np.random.default_rng(0)
    images = [rng.integers(0, 256, (240, 320, 3), dtype=np.uint8) for _ in range(3)]
    noise = np.stack([eae_run.noise(scene['seed'], 0, 0, r) for r in range(4)])
    lang = scene['language']

    b0 = adapter('base', B0).predict_action(images, state, lang, noise=noise[0])['actions']
    ck = adapter(VARIANT, CK)
    infer = ck.predict_action(images, state, lang, noise=noise[0])['actions']
    one = ck.predict_action(images, state, lang, noise=noise[:1], op='check')['actions'][0]
    four = ck.predict_action(images, state, lang, noise=noise, op='check')['actions']
    err = lambda a, b: float(np.abs(a-b).max())
    check('P1', err(infer, b0) < 2e-2, max_abs=err(infer, b0))
    check('P2', err(one, infer) < 2e-2, max_abs=err(one, infer))
    check('P3', err(four[0], one) < 2e-2, max_abs=err(four[0], one), spread_between_candidates=err(four[0], four[1]))
    (HERE/f't_bon_equiv_results_{CK.parent.name}.json').write_text(json.dumps(results, indent=2)+'\n')


if __name__ == '__main__':
    main()
