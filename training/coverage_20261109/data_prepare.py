"""Frozen CF coverage subsets/unions over existing physical image packs.

Only small metadata and state arrays are materialized. Images remain in their
original real directories: this is a dataset reader, not a symlink deployment.
The native CF item/chunk implementation is retained through an image-array view.
"""
from __future__ import annotations

import argparse
import collections
import hashlib
import itertools
import json
import math
import os
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
E = HERE.parents[1]
OLD_NAME = 'dev8_ep0_29_plus_motion_collection_v2_20261026T071319Z'
SCALE_NAME = 'scale16_s2000000_20261104_plus_existing_push_v1'
EXTRA_NAME = 'extra26_s4500000_20261106_v1'
MOTION_NUMERATOR, MOTION_DENOMINATOR = 8845, 82800
MOTION_FRACTION = MOTION_NUMERATOR / MOTION_DENOMINATOR


def read(path):
    return json.loads(Path(path).read_text())


def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda: f.read(8 * 1024**2), b''):
            h.update(chunk)
    return h.hexdigest()


def frozen_json(path, value):
    path = Path(path)
    encoded = json.dumps(value, indent=2, sort_keys=True) + '\n'
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        if path.read_text() != encoded:
            raise ValueError('Existing frozen file differs: ' + str(path))
    else:
        with path.open('x') as f:
            f.write(encoded)


def is_motion(s):
    return bool(s.get('is_motion_pair', False) or s.get('pair_id')) or 'motion/' in s['group']


def dependency(s):
    source = s['source']
    if source.startswith('/'):
        return Path(source)
    return E/'eval/results'/source/s['task']/f"episode{s['episode']:03d}/result.json"


def checked_seed(s, receipts):
    if 'seed' in s:
        seed = int(s['seed'])
    else:
        p = dependency(s)
        if str(p) not in receipts:
            value = read(p)
            receipts[str(p)] = dict(path=str(p), sha256=digest(p), task=value['task'],
                                    episode=value['episode'], seed=value['seed'])
        value = receipts[str(p)]
        assert value['task'] == s['task'] and value['episode'] == s['episode']
        seed = int(value['seed'])
    if seed < 200000 or s.get('split', 'train') != 'train':
        raise ValueError('Non-private or non-training source: ' + str(s))
    return seed


def describe(segments):
    tasks = sorted({s['task'] for s in segments})
    per_task = {}
    for task in tasks:
        group = [s for s in segments if s['task'] == task]
        per_task[task] = dict(segments=len(group), frames=sum(s['hi']-s['lo'] for s in group),
                              kinds=dict(collections.Counter(s['kind'] for s in group)),
                              motion_pair_segments=sum(is_motion(s) for s in group))
    return dict(tasks=tasks, task_count=len(tasks), segments=len(segments),
                frames=sum(s['hi']-s['lo'] for s in segments), per_task=per_task,
                per_kind=dict(collections.Counter(s['kind'] for s in segments)),
                actual_cf_positive_tasks=sorted({s['task'] for s in segments if s['kind'] != 'true'}),
                motion_pair_frames=sum(s['hi']-s['lo'] for s in segments if is_motion(s)))


def source_info(path):
    path = Path(path)
    segments = read(path/'segments.json')
    state = np.load(path/'state.npy', mmap_mode='r', allow_pickle=False)
    images = np.load(path/'images.npy', mmap_mode='r', allow_pickle=False)
    if tuple(state.shape) != (len(images), 14) or images.shape[1:] != (3, 240, 320, 3):
        raise ValueError('Unexpected pack shape: ' + str(path))
    historical = read(path/'sha256_manifest.json').get('files', {}) if (path/'sha256_manifest.json').exists() else {}
    return dict(path=str(path), frames=len(state), segments_sha256=digest(path/'segments.json'),
                state_sha256=digest(path/'state.npy'), images_bytes=(path/'images.npy').stat().st_size,
                images_shape=list(images.shape), images_sha256_previous=historical.get('images.npy', {}).get('sha256'),
                image_hash_note='Existing full-file hash retained if present; large images not rehashed during preparation')


def base_manifest(name, path, segments, sampler, sources):
    return dict(status='READY', protocol='coverage_cf_20261109_v1', name=name,
                cf_demos=str(path), cf_fraction=.25, standard_fraction=.75,
                standard_dataset='fore/robotwin2_clean50x50_official_pi05',
                steps_dir=str(E/'eval/step_annotations/clean50'),
                lowdim=str(E/'features/siglip_base_meanpool/lowdim.npz'),
                sampler=sampler, motion_fraction=MOTION_FRACTION, sampling_seed=42,
                counts=describe(segments), source_packs=sources,
                segments_sha256=digest(path/'segments.json'), state_sha256=digest(path/'state.npy'),
                sampling_note=('Exact existing uniform physical-frame sampler; no reordering or reweighting'
                               if sampler == 'native' else
                               'Fixed motion-pair fraction 8845/82800, matching scale16; both true and alternative motion branches'),
                heldout_policy='No held8 task or near-heldout shake_bottle_horizontally/stack_bowls_three in CF training')


def prepare_small8():
    path = E/'training/cf_demos'/OLD_NAME
    segments = read(path/'segments.json')
    counts = describe(segments)
    assert counts['frames'] == 82800 and counts['segments'] == 1627 and counts['motion_pair_frames'] == 8845
    receipts = {}
    for s in segments:
        checked_seed(s, receipts)
    manifest = base_manifest('small8', path, segments, 'native', [source_info(path)])
    manifest['source_receipt_dependencies'] = list(receipts.values())
    manifest['reference_runs'] = ['pnext_20261107_plain_s42_to9000', 'craft_20261101_obj14_fmonly_s42']
    frozen_json(HERE/'data_manifests/small8.json', manifest)
    return manifest


def choose_four(segments):
    choices = []
    for tasks in itertools.combinations(sorted({s['task'] for s in segments}), 4):
        selected = [s for s in segments if s['task'] in tasks]
        kinds = {s['kind'] for s in selected}
        if {'arm', 'object', 'motion'} <= kinds:
            choices.append((abs(2*len(selected)-len(segments)), tasks))
    _, chosen = min(choices)
    return list(chosen)


def segment_identity(s):
    # Preserve distinct private collection runs, deduplicate the same original
    # source segment even if encountered through two packed parent datasets.
    return (s['source'], s['task'], int(s['episode']), int(s['step']),
            str(s['variant']), s['caption'], s.get('pair_id'))


def prepare_virtual(name, sources, include=None, exclude=(), selection=None):
    path = HERE/'packs'/name
    manifest_path = HERE/'data_manifests'/(name+'.json')
    if manifest_path.exists():
        return read(manifest_path)
    if path.exists():
        raise RuntimeError('Partial pack retained; inspect before restarting: ' + str(path))
    receipts, seen, segments, spans, duplicates, excluded = {}, {}, [], [], [], []
    source_arrays = [np.load(p/'state.npy', mmap_mode='r', allow_pickle=False) for p in sources]
    total = 0
    for pack_id, source in enumerate(sources):
        original_segments = read(source/'segments.json')
        for source_segment_id, original in enumerate(original_segments):
            if original['task'] in exclude or (include is not None and original['task'] not in include):
                excluded.append(dict(pack=str(source), source_segment=source_segment_id, task=original['task']))
                continue
            identity = segment_identity(original)
            if identity in seen:
                prior = segments[seen[identity]]
                old_state = source_arrays[prior['coverage_source_pack_index']][prior['coverage_source_lo']:prior['coverage_source_hi']]
                new_state = source_arrays[pack_id][original['lo']:original['hi']]
                if not np.array_equal(old_state, new_state):
                    raise ValueError('Source identity collides with different action states: ' + repr(identity))
                duplicates.append(dict(pack=str(source), source_segment=source_segment_id, identity=list(identity)))
                continue
            length = original['hi'] - original['lo']
            seed = checked_seed(original, receipts)
            s = dict(original)
            s.update(lo=total, hi=total+length, seed=seed, is_motion_pair=is_motion(original),
                     group=f'coverage_pack{pack_id}/'+original['group'],
                     coverage_source_pack_index=pack_id, coverage_source_pack=str(source),
                     coverage_source_segment=source_segment_id, coverage_source_group=original['group'],
                     coverage_source_lo=original['lo'], coverage_source_hi=original['hi'])
            seen[identity] = len(segments)
            segments.append(s)
            spans.append([total, total+length, pack_id, original['lo']])
            total += length
    path.mkdir(parents=True)
    state = np.lib.format.open_memmap(path/'state.npy', mode='w+', dtype=np.float32, shape=(total, 14))
    for lo, hi, pack_id, original_lo in spans:
        state[lo:hi] = source_arrays[pack_id][original_lo:original_lo+hi-lo]
    state.flush()
    frozen_json(path/'segments.json', segments)
    image_view = dict(protocol='coverage_image_spans_v1', source_packs=[str(p) for p in sources], spans=spans)
    frozen_json(path/'IMAGE_VIEW.json', image_view)
    frozen_json(path/'SOURCE_RECEIPTS.json', list(receipts.values()))
    manifest = base_manifest(name, path, segments, 'motion_balanced', [source_info(p) for p in sources])
    manifest.update(image_view_sha256=digest(path/'IMAGE_VIEW.json'),
                    source_receipts_sha256=digest(path/'SOURCE_RECEIPTS.json'),
                    duplicates_removed=duplicates, excluded_tasks=sorted(exclude),
                    excluded_segment_count=len(excluded), selection=selection,
                    source_receipt_dependencies=[],
                    seed_provenance='Seed verified from original receipt where missing, embedded in new metadata; source strings retained unchanged',
                    logical_storage='Physical state/metadata with a read-only indexed image view of original physical source arrays; no symlinks')
    frozen_json(path/'DATA_READY.json', manifest)
    frozen_json(manifest_path, manifest)
    return manifest


def resolve_source(path):
    """Use explicit binding/CF root on H20; never create a directory link."""
    mapping = json.loads(os.environ.get('COVERAGE_SOURCE_MAP', '{}'))
    if path in mapping:
        candidate = Path(mapping[path])
    elif os.environ.get('COVERAGE_CF_ROOT'):
        candidate = Path(os.environ['COVERAGE_CF_ROOT'])/Path(path).name
    else:
        candidate = Path(path)
    if not (candidate/'images.npy').is_file():
        raise FileNotFoundError('Missing physical source image array: ' + str(candidate))
    return candidate


class ImageView:
    def __init__(self, definition):
        self.sources = [str(resolve_source(p)) for p in definition['source_packs']]
        self.spans = np.asarray(definition['spans'], dtype=np.int64)
        self.arrays = {}

    def __getstate__(self):
        return dict(sources=self.sources, spans=self.spans, arrays={})

    def __getitem__(self, key):
        frame, camera = key
        row = self.spans[int(np.searchsorted(self.spans[:, 1], frame, side='right'))]
        lo, hi, pack, source_lo = map(int, row)
        if not lo <= int(frame) < hi:
            raise IndexError(frame)
        if pack not in self.arrays:
            self.arrays[pack] = np.load(Path(self.sources[pack])/'images.npy', mmap_mode='r', allow_pickle=False)
        return self.arrays[pack][source_lo + int(frame) - lo, camera]


def balanced_frames(segments, seed=42):
    pools = [[], []]
    for s in segments:
        pools[int(is_motion(s))].append(np.arange(s['lo'], s['hi'], dtype=np.int64))
    if not all(pools):
        raise ValueError('Both motion pairs and ordinary CF segments are required')
    ordinary, motion = [np.concatenate(p) for p in pools]
    rng = np.random.default_rng(seed)
    rng.shuffle(ordinary); rng.shuffle(motion)
    units = math.ceil(max(len(motion)/MOTION_NUMERATOR, len(ordinary)/(MOTION_DENOMINATOR-MOTION_NUMERATOR)))
    indices = np.arange(units*MOTION_DENOMINATOR, dtype=np.int64)
    which = (indices+1)*MOTION_NUMERATOR//MOTION_DENOMINATOR > indices*MOTION_NUMERATOR//MOTION_DENOMINATOR
    frames = np.empty(len(indices), np.int64)
    frames[which] = motion[np.arange(int(which.sum())) % len(motion)]
    frames[~which] = ordinary[np.arange(int((~which).sum())) % len(ordinary)]
    return frames


_NATIVE_CF = None


def native_cf():
    global _NATIVE_CF
    if _NATIVE_CF is None:
        from openpi.training import data_loader as dl
        _NATIVE_CF = dl.CfDemoDataset
        if _NATIVE_CF is CoverageCfDataset:
            raise RuntimeError('Native CF class was not captured before install')
    return _NATIVE_CF


class CoverageCfDataset:
    """Module-level class is pickleable by the upstream spawn data workers."""
    CAMERAS = ('cam_high', 'cam_left_wrist', 'cam_right_wrist')

    def __init__(self, path, *args, **kwargs):
        native_cf().__init__(self, path, *args, **kwargs)
        view = Path(path)/'IMAGE_VIEW.json'
        if view.exists():
            self._images = ImageView(read(view))
            self._frames = balanced_frames(self._segments)

    def _chunk(self, s, t):
        return native_cf()._chunk(self, s, t)

    def __getitem__(self, index):
        return native_cf().__getitem__(self, index)

    def __len__(self):
        return native_cf().__len__(self)


def install(manifest_path=None):
    from openpi.training import data_loader as dl
    if manifest_path is not None:
        manifest = read(manifest_path)
        if manifest['status'] != 'READY':
            raise ValueError('Dataset not ready')
        if manifest['sampler'] == 'native':
            return
    native_cf()
    dl.CfDemoDataset = CoverageCfDataset


def prepare(names):
    source = E/'training/cf_demos'
    for name in names:
        if name == 'small8':
            manifest = prepare_small8()
        elif name == 'curve4':
            old_segments = read(source/OLD_NAME/'segments.json')
            chosen = choose_four(old_segments)
            manifest = prepare_virtual(name, [source/OLD_NAME], include=chosen,
                selection=dict(rule='Enumerate all 4-task subsets covering arm/object/motion; minimize absolute segment-count difference from half of dev8, tie-break task names lexicographically',
                               chosen_tasks=chosen, uses_only_training_metadata=True,
                               original_segments=len(old_segments)))
        elif name == 'curveall':
            held = read(E/'validation/scaleup_20261104/EVAL_PLAN.json')['cf_unseen_tasks8']
            excluded = sorted(set(held) | {'shake_bottle_horizontally', 'stack_bowls_three'})
            manifest = prepare_virtual(name, [source/SCALE_NAME, source/EXTRA_NAME], exclude=excluded,
                selection=dict(rule='Union scale16 and extra26; exclude held8 and two named near-heldout tasks; deduplicate original source segment identities',
                               held8_tasks=held))
        else:
            raise ValueError(name)
        print(json.dumps(dict(name=name, manifest=str(HERE/'data_manifests'/(name+'.json')),
                              counts=manifest['counts'], cf_demos=manifest['cf_demos'])), flush=True)


def spawn_probe(dataset, frame_index, output):
    # Imports in a clean spawned worker, as used by the native TorchDataLoader.
    item = dataset[np.int64(frame_index)]
    output.put(dict(prompt=item['prompt'], action_sha256=hashlib.sha256(item['action'].tobytes()).hexdigest()))


def cpu_check():
    import multiprocessing
    import pickle
    import sys
    sys.path.insert(0, str(E/'training'))
    import eae_config
    eae_config.prepare_imports()
    from openpi.training import data_loader as dl
    native = dl.CfDemoDataset
    results = {}
    for name in ('small8', 'curve4', 'curveall'):
        manifest = read(HERE/'data_manifests'/(name+'.json'))
        dataset = CoverageCfDataset(manifest['cf_demos'], 50, 25, (6, 13))
        sources = [native(x['path'], 50, 25, (6, 13)) for x in manifest['source_packs']]
        if name == 'small8':
            assert np.array_equal(dataset._frames, np.arange(82800))
        else:
            motion = np.array([is_motion(s) for s in dataset._segments])
            mask = motion[dataset._seg_of[dataset._frames]]
            assert int(mask.sum())*MOTION_DENOMINATOR == len(mask)*MOTION_NUMERATOR
            assert set(dataset._frames.tolist()) == set(range(len(dataset._state)))
        rng = np.random.default_rng(42)
        frames = {0, len(dataset._state)-1}
        for i in rng.choice(len(dataset._segments), size=min(16, len(dataset._segments)), replace=False):
            seg = dataset._segments[int(i)]
            frames.update((seg['lo'], seg['hi']-1))
        frame_to_index = {int(f): i for i, f in enumerate(dataset._frames)}
        for frame in sorted(frames):
            s = dataset._segments[dataset._seg_of[frame]]
            if name == 'small8':
                pack, original_frame = 0, frame
            else:
                pack = s['coverage_source_pack_index']
                original_frame = s['coverage_source_lo'] + frame - s['lo']
            actual = dataset[np.int64(frame_to_index[frame])]
            expected = sources[pack][np.int64(original_frame)]
            for key in ('observation.state', 'action', *('observation.images.'+c for c in dataset.CAMERAS)):
                assert np.array_equal(actual[key], expected[key]), (name, frame, key)
            assert actual['prompt'] == expected['prompt']
        # Native small8 image memmap is lazily opened after the workers spawn.
        # Reset it to that actual spawn state, instead of serializing 57 GB.
        if name == 'small8':
            dataset._images = None
        copy = pickle.loads(pickle.dumps(dataset))
        assert np.array_equal(copy[np.int64(0)]['action'], dataset[np.int64(0)]['action'])
        results[name] = dict(status='PASS', unique_frames=len(dataset._state), sampler_length=len(dataset),
                              compared_source_items=len(frames), metadata_sha256=manifest['segments_sha256'],
                              state_sha256=manifest['state_sha256'], pickle_roundtrip=True)
        if name == 'curve4':
            context = multiprocessing.get_context('spawn')
            output = context.Queue()
            proc = context.Process(target=spawn_probe, args=(dataset, 0, output))
            proc.start()
            observed = output.get(timeout=90)
            proc.join(timeout=10)
            assert proc.exitcode == 0, proc.exitcode
            expected = dataset[np.int64(0)]
            assert observed['action_sha256'] == hashlib.sha256(expected['action'].tobytes()).hexdigest()
            results[name]['clean_spawn_worker'] = True
    report = dict(status='PASS', checks=results, implementation_sha256=digest(__file__),
                  no_gpu=True, invariants=['Native action chunks and captions unchanged',
                  'Image content matches source pack at sampled segment boundaries',
                  'All selected frames retained', 'Exact fixed motion ratio on virtual packs',
                  'Native small8 physical order unchanged', 'Spawn/pickle compatible'])
    frozen_json(HERE/'data_manifests/CPU_CHECK.json', report)
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--prepare', nargs='+', choices=['small8', 'curve4', 'curveall'],
                        default=['small8', 'curve4', 'curveall'])
    parser.add_argument('--cpu-check', action='store_true')
    args = parser.parse_args()
    if args.cpu_check:
        cpu_check()
    else:
        prepare(args.prepare)
