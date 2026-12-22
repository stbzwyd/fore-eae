"""Read one real native full-data CPU batch plus episode-tail samples; no model load."""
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
from full_entry_r1 import with_near_v15
from full_targets_r1 import install, RawDelta16TargetDataset
import jax
import numpy as np
from openpi.training import data_loader


def main():
    install()
    os.environ['EAE_FEATURES_DIR'] = str(ROOT/'features/siglip_base_meanpool')
    for key in list(os.environ):
        if key.startswith('EAE_CF_'):
            os.environ.pop(key)
    _, original = eae_config.build_config(variant='base', exp_name='near_v15_full_cpu_only', fsdp_devices=1, steps=50)
    config = dataclasses.replace(with_near_v15(original, 'AUX'), batch_size=1, num_workers=0)
    dc = config.data.create(config.assets_dirs, config.model)
    raw = data_loader.create_torch_dataset(dc, 50, config.model)
    dataset = data_loader.transform_dataset(raw, dc, model_config=config.model)
    assert len(raw) == len(dataset) == 549787
    assert isinstance(dataset, RawDelta16TargetDataset)
    first, edge, tail = dataset[0], dataset[79], dataset[95]
    features = np.load(ROOT/'features/siglip_base_meanpool/features.npy', mmap_mode='r')
    np.testing.assert_array_equal(first['fs_target'][0], features[16].astype(np.float32)-features[0].astype(np.float32))
    assert float(first['fs_valid'][0]) == float(edge['fs_valid'][0]) == 1.
    assert float(tail['fs_valid'][0]) == 0. and tail['actions'].shape == (50, 32)
    loader = data_loader.create_data_loader(config, sharding=jax.sharding.SingleDeviceSharding(jax.devices()[0]), shuffle=False)
    observation, actions = next(iter(loader))
    assert actions.shape == (1, 50, 32) and observation.fs_target.shape == (1, 1, 3, 2048)
    np.testing.assert_array_equal(observation.fs_target[0], first['fs_target'])
    np.testing.assert_array_equal(actions[..., 14:], 0.)
    end = np.load(ROOT/'features/siglip_base_meanpool/episode_end.npy', mmap_mode='r')
    count = int(np.count_nonzero(np.arange(len(end))+16 <= end))
    assert count == 509787
    assert 'sparse_loader' not in sys.modules
    result = dict(status='PASS_NATIVE_FULL_BASE_CPU_BATCH_R1', full_frames=len(dataset),
        valid_future16=count, masked_aux_tail_frames=len(dataset)-count,
        task_prompts='native PromptFromLeRobotTask; no CF/step-caption replacement',
        actual_native_loader=True, sparse_loader_imported=False,
        transformed_batch_shape=list(actions.shape), future_target_shape=list(observation.fs_target.shape),
        first_real_target_exact=True, frame79_valid=True, frame95_future_masked_but_FM_retained=True,
        target_normalization='raw delta16: mean0/std1',
        model_loaded=False, gpu_used=False, optimizer_updates=0,
        source_sha256={p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in
            [Path(__file__), HERE/'full_entry_r1.py', HERE/'full_targets_r1.py']})
    folder = HERE/'validation'; folder.mkdir(exist_ok=True)
    with (folder/'full_r1_cpu_acceptance.json').open('x') as f:
        json.dump(result, f, indent=2); f.write('\n')
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
