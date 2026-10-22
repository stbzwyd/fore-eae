#!/usr/bin/env python3
"""B1-W detail: how do checkA's non-check parameters differ from B0's? (bf16 cast of frozen params vs training)"""
from pathlib import Path
import sys

RUN = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RUN/'training'))
import eae_config  # noqa: E402

eae_config.prepare_imports()
import flax.traverse_util  # noqa: E402
import ml_dtypes  # noqa: E402
import numpy as np  # noqa: E402

from openpi.models import model as _model  # noqa: E402

B0 = RUN.parents[0]/'20261019_pi05_control_confirmation/checkpoints/pi05_aloha_full_base/robotwin2_clean50x50_seed42_50k/30000/params'
BASE = Path(eae_config.CONTROL)/'assets/pi05_base_official_jax/params'
CK = RUN/'checkpoints/pi05_aloha_full_base/checkA_5k/5000/params'
flat = {n: flax.traverse_util.flatten_dict(_model.restore_params(p, restore_type=np.ndarray)) for n, p in (('b0', B0), ('ck', CK), ('base', BASE))}
for k in sorted(flat['b0'], key=lambda k: '/'.join(map(str, k))):
    b0, ck, base = (flat[n][k] for n in ('b0', 'ck', 'base'))
    b0f, ckf = b0.astype(np.float32), ck.astype(np.float32)
    cast = b0f.astype(ml_dtypes.bfloat16).astype(np.float32)
    rel = np.abs(ckf-b0f).max()/max(np.abs(b0f).max(), 1e-12)
    print('/'.join(map(str, k)), b0.dtype, ck.dtype, f'rel_to_b0 {rel:.2e}', f'ck==bf16(b0) {np.array_equal(ckf, cast)}',
          f'ck-base {float(np.abs(ckf-base.astype(np.float32)).max()):.2e}', f'b0-base {float(np.abs(b0f-base.astype(np.float32)).max()):.2e}', flush=True)
