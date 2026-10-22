"""Expert-plan provenance and atomic array writes for E5 (no simulator imports)."""
import hashlib
import json
import os
from pathlib import Path
import shutil


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def expert_identity(out, root):
    """Plan hash and whether this scene uses the exact plan copied from the paired source."""
    out, root = Path(out), Path(root)
    sha = digest(out/'expert.pkl')
    manifest = root/'expert_pairing.json'
    paired = False
    if manifest.exists():
        relative = str((out/'expert.pkl').relative_to(root))
        paired = any(item['path'] == relative and item['status'] == 'paired' and item['sha256'] == sha
                     for item in json.loads(manifest.read_text())['entries'])
    return dict(expert_sha256=sha, expert_paired=paired)


def copy_experts(source, destination, tasks, episodes):
    """Copy only missing expert caches, never replace a plan used by a resumed rollout."""
    from eae_launch import atomic
    source, destination = Path(source).resolve(), Path(destination).resolve()
    if source == destination:
        raise ValueError('expert source and destination must differ')
    source_spec = json.loads((source/'spec.json').read_text())
    dest_spec = json.loads((destination/'spec.json').read_text())
    if source_spec.get('scene_panel') != dest_spec.get('scene_panel'):
        raise ValueError('expert source must use the same scene panel')
    entries = []
    for task in tasks:
        for episode in episodes:
            relative = Path(task)/f'episode{episode:03d}'/'expert.pkl'
            src, dst = source/relative, destination/relative
            if task not in source_spec['tasks'] or episode not in source_spec['episodes'] or not src.exists():
                entries.append(dict(path=str(relative), status='missing_source'))
                continue
            if not dst.exists():
                if (dst.parent/'result.json').exists() or (dst.parent/'rows.json').exists():
                    raise ValueError(f'cannot attach a new expert to existing results: {dst.parent}')
                dst.parent.mkdir(parents=True, exist_ok=True)
                tmp = dst.with_name(f'expert.pkl.{os.getpid()}.partial')
                shutil.copyfile(src, tmp); tmp.replace(dst)
            sha = digest(src)
            if digest(dst) != sha:
                raise ValueError(f'expert plan differs from source: {dst}')
            entries.append(dict(path=str(relative), status='paired', sha256=sha))
    receipt = dict(source=str(source), entries=entries,
                   paired=sum(e['status'] == 'paired' for e in entries), total=len(entries))
    atomic(destination/'expert_pairing.json', receipt)
    return receipt


def save_npz(path, **arrays):
    import numpy as np
    path = Path(path)
    tmp = path.with_name(path.name+f'.{os.getpid()}.partial')
    with tmp.open('wb') as stream:
        np.savez_compressed(stream, **arrays)
    tmp.replace(path)
