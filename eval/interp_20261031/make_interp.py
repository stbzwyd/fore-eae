"""CPU-only, immutable checkpoint interpolation for the approved 2026-10-31 study.

Use the openpi-fore-v2 Python. No optimizer, training state, or frozen reference
is read. Existing endpoints and outputs are never overwritten.
"""
from __future__ import annotations

import argparse
import datetime
import gc
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys
import time

# Must precede imports that could initialize a JAX backend.
os.environ['CUDA_VISIBLE_DEVICES'] = ''
os.environ['JAX_PLATFORMS'] = 'cpu'
os.environ['JAX_PLATFORM_NAME'] = 'cpu'
os.environ['XLA_PYTHON_CLIENT_PREALLOCATE'] = 'false'
for key in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS',
            'NUMEXPR_NUM_THREADS', 'TF_NUM_INTRAOP_THREADS', 'TF_NUM_INTEROP_THREADS'):
    os.environ[key] = '4'

import jax
import numpy as np
import orbax.checkpoint as ocp

HERE = Path(__file__).resolve().parent
E = HERE.parents[1]
BASE = E / 'checkpoints/pi05_aloha_full_base'
GROUPS = {
    'fm42_e4w01': ('motiona100_20261027_v2_push_s42', 'explore_e4_swappref_s42'),
    'fm43_press43': ('motiona100_20261027_v2_push_s43', 'motiona100_20261029_v2_push_press_s43'),
}


def now():
    return datetime.datetime.now(datetime.timezone.utc).isoformat()


def write_new(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('x') as stream:
        json.dump(value, stream, indent=2, ensure_ascii=False, allow_nan=False)
        stream.write('\n')
        stream.flush()
        os.fsync(stream.fileno())


def digest(path):
    value = hashlib.sha256()
    with Path(path).open('rb') as stream:
        while chunk := stream.read(8 * 1024 * 1024):
            value.update(chunk)
    return value.hexdigest()


def files(directory):
    directory = Path(directory)
    return {str(p.relative_to(directory)): {'bytes': p.stat().st_size, 'sha256': digest(p)}
            for p in sorted(directory.rglob('*')) if p.is_file()}


def leaf_digest(value):
    return hashlib.sha256(memoryview(np.ascontiguousarray(value)).cast('B')).hexdigest()


def flat(tree):
    paths, structure = jax.tree_util.tree_flatten_with_path(tree)
    return [(jax.tree_util.keystr(key), value) for key, value in paths], structure


def check_pair(a, b):
    aa, sa = flat(a)
    bb, sb = flat(b)
    if sa != sb or [k for k, _ in aa] != [k for k, _ in bb]:
        raise ValueError('Endpoint parameter tree structures differ')
    for (key, x), (_, y) in zip(aa, bb, strict=True):
        if x.shape != y.shape or x.dtype != y.dtype:
            raise ValueError(f'Endpoint shape/dtype differs: {key}: {x.shape}/{x.dtype} vs {y.shape}/{y.dtype}')
        if not np.issubdtype(x.dtype, np.floating) and x.dtype.name != 'bfloat16':
            if not np.array_equal(x, y):
                raise ValueError('Non-floating endpoint differs: ' + key)
    return aa, bb, sa


def blend(a, b, alpha):
    aa, bb, structure = check_pair(a, b)
    values = []
    for (key, x), (_, y) in zip(aa, bb, strict=True):
        if np.issubdtype(x.dtype, np.floating) or x.dtype.name == 'bfloat16':
            # float32 arithmetic, including endpoints. No shortcut or source mutation.
            z = x.astype(np.float32, copy=True)
            z *= np.float32(1.0 - alpha)
            right = y.astype(np.float32, copy=True)
            right *= np.float32(alpha)
            z += right
            del right
            z = z.astype(x.dtype, copy=False)
            if not np.isfinite(z).all():
                raise ValueError('Nonfinite interpolated parameter: ' + key)
        else:
            z = x.copy()
        values.append(z)
    return jax.tree_util.tree_unflatten(structure, values)


def assert_exact(a, b):
    aa, bb, _ = check_pair(a, b)
    records = []
    for (key, x), (_, y) in zip(aa, bb, strict=True):
        # Byte equality is stronger than allclose/array_equal and covers signed zero.
        hx, hy = leaf_digest(x), leaf_digest(y)
        if hx != hy:
            raise ValueError('Exact endpoint/readback equality failed: ' + key)
        records.append({'path': key, 'shape': list(x.shape), 'dtype': str(x.dtype),
                        'elements': int(x.size), 'bytes': int(x.nbytes), 'sha256': hx})
    return records


def restore(path):
    with ocp.PyTreeCheckpointer() as checkpointer:
        metadata = checkpointer.metadata(path)
        if set(metadata) != {'params'}:
            raise ValueError('Expected only policy params item, got ' + repr(list(metadata)))
        if any('reference' in key.lower() or 'ref_params' in key.lower() for key, _ in flat(metadata)[0]):
            raise ValueError('Reference-like subtree found inside inference params; inspect before interpolation')
        restore_args = jax.tree.map(lambda _: ocp.ArrayRestoreArgs(restore_type=np.ndarray), metadata)
        return checkpointer.restore(path, args=ocp.args.PyTreeRestore(item=metadata, restore_args=restore_args))


def assets_equal(fm, other):
    aa, bb = files(fm / 'assets'), files(other / 'assets')
    if not aa or aa != bb:
        raise ValueError('Endpoint assets/norm stats file names, bytes, or SHA differ')
    if not any(k.endswith('norm_stats.json') for k in aa):
        raise ValueError('No normalization statistics in endpoint assets')
    return aa


def self_test():
    a = {'params': {'x': np.array([-3., 0., 4.], dtype=np.float32), 'i': np.array([7], np.int32)}}
    b = {'params': {'x': np.array([5., 2., -8.], dtype=np.float32), 'i': np.array([7], np.int32)}}
    assert_exact(blend(a, b, 0), a)
    assert_exact(blend(a, b, 1), b)
    assert np.array_equal(blend(a, b, .5)['params']['x'], np.array([1., 1., -2.], np.float32))
    for bad in [dict(params={'x': b['params']['x']}),
                dict(params={'x': b['params']['x'].astype(np.float64), 'i': b['params']['i']}),
                dict(params={'x': b['params']['x'][:2], 'i': b['params']['i']}),
                dict(params={'x': b['params']['x'], 'i': np.array([8], np.int32)})]:
        try:
            check_pair(a, bad)
        except ValueError:
            pass
        else:
            raise AssertionError('Malformed pair was not rejected')
    return {'status': 'PASS', 'cases': ['alpha0_exact', 'alpha1_exact', 'alpha05_value',
                                      'tree_mismatch', 'dtype_mismatch', 'shape_mismatch', 'nonfloat_mismatch']}


def run_group(group):
    fm_name, x_name = GROUPS[group]
    fm, other = [BASE / n / '5000' for n in (fm_name, x_name)]
    group_dir = HERE / group
    group_dir.mkdir(exist_ok=False)
    asset_manifest = assets_equal(fm, other)
    byte_size = sum(p.stat().st_size for p in (fm / 'params').rglob('*') if p.is_file())
    required = 5 * byte_size + 50 * 1024**3
    if shutil.disk_usage(BASE).free < required:
        raise RuntimeError(f'Insufficient disk: require {required} bytes including 50GiB reserve')
    start = {'created_utc': now(), 'group': group, 'fm': str(fm), 'other': str(other),
             'assets_sha256': asset_manifest, 'policy_only': True, 'reference_loaded': False,
             'cuda_visible_devices': os.environ['CUDA_VISIBLE_DEVICES'], 'jax_platforms': os.environ['JAX_PLATFORMS'],
             'data_note': 'I1 uses the same push data recipe; I2 press endpoint includes extra press→raise demonstrations.',
             'disk_required_bytes': required, 'disk_free_bytes': shutil.disk_usage(BASE).free,
             'script_sha256': digest(__file__)}
    write_new(group_dir / 'STARTED.json', start)
    print(now(), group, 'hash_source', flush=True)
    source = {str(p): files(p) for p in [fm / 'params', other / 'params']}
    write_new(group_dir / 'SOURCE_FILES.json', source)
    print(now(), group, 'restore_fm', flush=True)
    a = restore(fm / 'params')
    print(now(), group, 'restore_other', flush=True)
    b = restore(other / 'params')
    aa, bb, _ = check_pair(a, b)
    source_leaves = []
    for (key, x), (_, y) in zip(aa, bb, strict=True):
        if not np.isfinite(x).all() or not np.isfinite(y).all():
            raise ValueError('Nonfinite source endpoint: ' + key)
        source_leaves.append({'path': key, 'shape': list(x.shape), 'dtype': str(x.dtype),
                              'fm_sha256': leaf_digest(x), 'other_sha256': leaf_digest(y)})
    write_new(group_dir / 'SOURCE_TREE.json', {'leaves': source_leaves, 'n_leaves': len(aa),
                                            'total_elements': sum(int(x.size) for _, x in aa),
                                            'top_keys': sorted(a['params']), 'reference_loaded': False})
    outputs = []
    # Save real computed endpoints too, so the service-zero test is not a symlink tautology.
    for alpha in (0., 1., .3, .5, .7):
        suffix = f'{round(alpha * 100):03d}'
        output = (group_dir / 'validation_endpoints' / ('a' + suffix) / '5000'
                  if alpha in (0., 1.) else BASE / f'interp_{group}_a{suffix}' / '5000')
        output.mkdir(parents=True, exist_ok=False)
        print(now(), group, 'interpolate', alpha, flush=True)
        params = blend(a, b, alpha)
        endpoint_proof = assert_exact(params, a if alpha == 0 else b) if alpha in (0., 1.) else None
        expected = [{'path': key, 'shape': list(v.shape), 'dtype': str(v.dtype), 'sha256': leaf_digest(v)}
                    for key, v in flat(params)[0]]
        print(now(), group, 'save', alpha, flush=True)
        with ocp.PyTreeCheckpointer() as checkpointer:
            checkpointer.save(output / 'params', args=ocp.args.PyTreeSave(params))
        shutil.copytree(fm / 'assets', output / 'assets', copy_function=shutil.copy2)
        if files(output / 'assets') != asset_manifest:
            raise ValueError('Output assets changed during copy')
        del params
        gc.collect()
        print(now(), group, 'readback', alpha, flush=True)
        restored = restore(output / 'params')
        actual = [{'path': key, 'shape': list(v.shape), 'dtype': str(v.dtype), 'sha256': leaf_digest(v)}
                  for key, v in flat(restored)[0]]
        if actual != expected:
            raise ValueError('Serialized checkpoint readback differs from interpolation')
        if alpha in (0., 1.):
            assert_exact(restored, a if alpha == 0 else b)
        del restored
        gc.collect()
        output_files = {'params': files(output / 'params'), 'assets': files(output / 'assets')}
        proof = {'status': 'PASS_CPU_CHECKPOINT', 'created_utc': now(), 'group': group,
                 'alpha': alpha, 'output': str(output), 'source_endpoints': [str(fm), str(other)],
                 'source_manifest': str(group_dir / 'SOURCE_FILES.json'),
                 'source_manifest_sha256': digest(group_dir / 'SOURCE_FILES.json'),
                 'policy_only': True, 'interpolation_compute_dtype': 'float32',
                 'serialized_readback_exact': True, 'endpoint_exact': endpoint_proof,
                 'tree': expected, 'output_files': output_files,
                 'service': 'plain', 'service_script': str(E / 'eval/eae_serve.py'),
                 'variant': 'check', 'inference_assets_asset_id': 'fore/robotwin2_clean50x50_official_pi05',
                 'service_validation': 'PENDING_GPU; CPU completion is not a serving proof',
                 'step': 'derived from 5000-step endpoint weights; no new training'}
        receipt = group_dir / f'a{suffix}.json'
        write_new(receipt, proof)
        outputs.append({'alpha': alpha, 'checkpoint': str(output), 'receipt': str(receipt),
                        'receipt_sha256': digest(receipt)})
        print(now(), group, 'complete', alpha, flush=True)
    del a, b, aa, bb
    gc.collect()
    ready = dict(status='PASS_CPU_ONLY', group=group, created_utc=now(), outputs=outputs,
                 validation='all tree/shape/dtype/assets match; endpoint 0/1 byte-identical; all outputs reloaded and leaf-SHA matched',
                 gpu_service_validation='PENDING', source=start)
    write_new(group_dir / 'READY.json', ready)
    return ready


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--group', choices=list(GROUPS) + ['all'], default='all')
    parser.add_argument('--self-test', action='store_true')
    args = parser.parse_args()
    test = self_test()
    if args.self_test:
        print(json.dumps(test))
        return 0
    write_new(HERE / f'SELF_TEST_{args.group}.json', test)
    selected = list(GROUPS) if args.group == 'all' else [args.group]
    result = [run_group(group) for group in selected]
    write_new(HERE / f'READY_{args.group}.json', {'status': 'PASS_CPU_ONLY', 'groups': result,
                                               'gpu_service_validation': 'PENDING', 'created_utc': now()})
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
