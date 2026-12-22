"""CPU-only native same-seed input equality: FM future-I/O bypass vs AUX targets."""
import dataclasses
import hashlib
import json
import os
from pathlib import Path
import sys

os.environ.update(CUDA_VISIBLE_DEVICES='', JAX_PLATFORMS='cpu')
if hasattr(os, 'sched_getaffinity'):
    os.sched_setaffinity(0, set(sorted(os.sched_getaffinity(0))[:4]))
HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path[:0] = [str(ROOT/'training'), str(HERE)]
import eae_config
eae_config.prepare_imports()
from full_entry_r2 import with_near_v15
from full_targets_r2 import install, NoFutureTargetDataset
from full_targets_r1 import RawDelta16TargetDataset
import jax
import numpy as np
from openpi.training import data_loader


def main():
    for key in list(os.environ):
        if key.startswith('EAE_CF_'):
            os.environ.pop(key)
    _, original = eae_config.build_config(variant='base', exp_name='near_v15_full_cpu_r2_only', fsdp_devices=1, steps=50)
    config = dataclasses.replace(with_near_v15(original, 'FM'), batch_size=2, num_workers=0, seed=42)
    dc = config.data.create(config.assets_dirs, config.model)
    raw = data_loader.create_torch_dataset(dc, 50, config.model)
    install('FM')
    os.environ['EAE_FEATURES_DIR'] = str(HERE/'deliberately_absent_unused_future')
    fm = data_loader.transform_dataset(raw, dc, model_config=config.model)
    assert isinstance(fm, NoFutureTargetDataset) and len(fm) == 549787
    install('AUX')
    os.environ['EAE_FEATURES_DIR'] = str(ROOT/'features/siglip_base_meanpool')
    aux = data_loader.transform_dataset(raw, dc, model_config=config.model)
    assert isinstance(aux, RawDelta16TargetDataset) and len(aux) == len(fm)
    kwargs = dict(local_batch_size=2, shuffle=True, seed=42, num_workers=0,
                  num_batches=1, sharding=jax.sharding.SingleDeviceSharding(jax.devices()[0]))
    fbatch = next(iter(data_loader.TorchDataLoader(fm, **kwargs)))
    abatch = next(iter(data_loader.TorchDataLoader(aux, **kwargs)))
    assert 'fs_target' not in fbatch and 'fs_valid' not in fbatch
    assert set(abatch) - set(fbatch) == {'fs_target', 'fs_valid'}
    leaves = []
    def equal(a, b, key):
        if isinstance(a, dict):
            assert set(a) == set(b)
            for name in a:
                equal(a[name], b[name], key+'/'+name)
        else:
            np.testing.assert_array_equal(np.asarray(a), np.asarray(b), err_msg=key)
            leaves.append(key)
    equal(fbatch, {k:v for k,v in abatch.items() if k in fbatch}, 'batch')
    assert not (HERE/'deliberately_absent_unused_future').exists()
    assert 'sparse_loader' not in sys.modules
    result = dict(status='PASS_NATIVE_FULL_BASE_SAME_SEED_R2',
        gpu_used=False, model_loaded=False, optimizer_updates=0, full_frames=len(fm),
        native_shuffle_seed=42, native_batch_size=2, compared_main_fields=leaves,
        actual_actions_shape=list(fbatch['actions'].shape),
        same_main_RGB_state_tokens_actions_exact=True,
        FM_future_path_deliberately_missing_but_success=True,
        AUX_extra_fields=['fs_target', 'fs_valid'],
        AUX_target_shape=list(abatch['fs_target'].shape), sparse_loader_imported=False,
        source_sha256={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in
                       [Path(__file__), HERE/'full_entry_r2.py', HERE/'full_targets_r2.py', HERE/'full_targets_r1.py']})
    out = HERE/'validation/full_r2_cpu_acceptance.json'
    with out.open('x') as f:
        json.dump(result, f, indent=2); f.write('\n')
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
