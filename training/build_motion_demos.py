"""Pack independently verified PRIVATE motion pairs for the unchanged CfDemoDataset.

Only train-split positives are used. Failed/unexecuted/validation/test pairs never
enter training. --base-cf optionally writes a NEW combined CF dataset; otherwise
this writes motion-only data. No loader, old dataset, queue, or model is changed.
"""
import argparse
import copy
import json
from pathlib import Path

import numpy as np

import prepare_motion_pairs as contract

CAMERAS = ('head', 'left', 'right')


def select_pairs(plan, plan_path, validation):
    contract.verify_plan(plan)
    plan_sha = contract.digest(plan_path)
    contract.require(validation.get('protocol') == 'motion_pair_validation_v1' and
                     validation.get('plan_sha256') == plan_sha, 'Validation belongs to another plan')
    candidates = {c['pair_id']: c for c in plan['candidates']}
    selected, seen = [], set()
    for row in validation['results']:
        pair_id = row['pair_id']
        contract.require(pair_id in candidates and pair_id not in seen, 'Unknown/duplicate validation identity')
        seen.add(pair_id)
        if row.get('positive') is not True or row.get('status') != 'positive_verified':
            continue
        c = candidates[pair_id]
        if c['split'] != 'train':
            continue
        path = Path(row['receipt_path'])
        contract.require(contract.digest(path) == row['receipt_sha256'], 'Validated receipt changed')
        receipt = contract.load(path)
        evidence = contract.validate_execution(c, receipt, path, plan_sha, plan['thresholds'])
        selected.append((c, path, receipt, evidence))
    contract.require(selected, 'No independently verified train-split motion pairs; nothing packed')
    return selected


def pack(plan_path, validation_path, out, base_cf=None):
    out = Path(out).resolve()
    contract.require(not out.exists(), 'Refuse existing output; use a new dataset directory')
    plan, validation = contract.load(plan_path), contract.load(validation_path)
    pairs = select_pairs(plan, plan_path, validation)
    segments, sources, total = [], [], 0
    base_state = base_images = None
    if base_cf:
        base_cf = Path(base_cf).resolve()
        base_state = np.load(base_cf/'state.npy', mmap_mode='r', allow_pickle=False)
        base_images = np.load(base_cf/'images.npy', mmap_mode='r', allow_pickle=False)
        contract.require(base_state.ndim == 2 and base_state.shape[1] == 14 and
                         base_images.shape == (len(base_state), 3, 240, 320, 3) and
                         base_images.dtype == np.uint8, 'Invalid original CF dataset dimensions')
        for original in contract.load(base_cf/'segments.json'):
            s = copy.deepcopy(original)
            contract.require(s['lo'] == total and s['hi'] > s['lo'], 'Base CF segments are not contiguous')
            total = s['hi']; segments.append(s)
        contract.require(total == len(base_state), 'Base CF segments do not cover its frames')
        sources.append(dict(kind='base_cf', path=str(base_cf), frames=total,
                            segments_sha256=contract.digest(base_cf/'segments.json'),
                            state_sha256=contract.digest(base_cf/'state.npy')))
    base_frames = total
    records = []
    for candidate, path, receipt, evidence in pairs:
        for branch, other in (('true', 'alternative'), ('alternative', 'true')):
            artifact = Path(evidence[branch]['artifact_path'])
            n = evidence[branch]['frames']
            s = dict(lo=total, hi=total+n, caption=candidate[branch]['caption'],
                     negatives=[candidate[other]['caption']], group='motion/'+candidate['pair_id'],
                     task=candidate['task'], episode=candidate['episode'], seed=candidate['seed'],
                     step=candidate['step'], variant='motion_'+branch, kind='true' if branch=='true' else 'motion',
                     source=str(path), pair_id=candidate['pair_id'], split='train',
                     pairing_scope='same initial physical state only; each suffix frame is a positive for its own branch state',
                     artifact_sha256=evidence[branch]['artifact_sha256'])
            segments.append(s); records.append((s, artifact)); total += n
        sources.append(dict(kind='motion_pair', pair_id=candidate['pair_id'], path=str(path),
                            receipt_sha256=contract.digest(path)))
    out.mkdir(parents=True, exist_ok=False)
    images = np.lib.format.open_memmap(out/'images.npy', mode='w+', dtype=np.uint8,
                                      shape=(total, 3, 240, 320, 3))
    state = np.lib.format.open_memmap(out/'state.npy', mode='w+', dtype=np.float32, shape=(total, 14))
    if base_frames:
        for lo in range(0, base_frames, 128):
            hi = min(lo+128, base_frames)
            state[lo:hi] = base_state[lo:hi]; images[lo:hi] = base_images[lo:hi]
    for s, artifact in records:
        with np.load(artifact, allow_pickle=False) as z:
            state[s['lo']:s['hi']] = z['qpos']
            for index, camera in enumerate(CAMERAS):
                contract.require(z[camera].shape == (s['hi']-s['lo'], 240, 320, 3),
                                 'Training RGB resolution differs from original CF data')
                images[s['lo']:s['hi'], index] = z[camera]
    state.flush(); images.flush()
    (out/'segments.json').write_text(json.dumps(segments, indent=1)+'\n')
    summary = dict(protocol='motion_cf_dataset_v1', created_utc=contract.now(), frames=total,
                   packer_sha256=contract.digest(__file__),
                   base_frames=base_frames, motion_frames=total-base_frames, segments=len(segments),
                   motion_pairs=len(pairs), motion_segments=len(records), train_only=True,
                   plan_sha256=contract.digest(plan_path), validation_sha256=contract.digest(validation_path),
                   sources=sources, action_convention='state[t]=qpos[t]; action[t]=qpos[t+1], endpoint held by unchanged CfDemoDataset',
                   old_loader_modified=False, old_dataset_modified=False,
                   paired_loss_note='The existing loader shifts sibling arm joints at later times; this is not a verified counterfactual expert action from the current later-frame state. A strict same-state paired objective must use the common start or re-simulate alternatives from that state.',
                   sampling_note='Use original total CF fraction for a fixed-budget data baseline; extra motion reduces original CF share unless a separately matched sampling control is used.')
    (out/'summary.json').write_text(json.dumps(summary, indent=2)+'\n')
    return summary


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--plan', required=True, type=Path)
    p.add_argument('--validation', required=True, type=Path)
    p.add_argument('--out', required=True, type=Path)
    p.add_argument('--base-cf', type=Path)
    args = p.parse_args()
    print(json.dumps(pack(args.plan, args.validation, args.out, args.base_cf), indent=2))


if __name__ == '__main__':
    main()
