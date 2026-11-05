"""Separate deterministic original-expert planning failures from infrastructure errors."""
import hashlib
from pathlib import Path


def classify(manifest, read):
    root = Path(manifest['results_path'])
    expected = {root/s['task']/f"episode{s['episode']:03d}"/'execution_error.json'
                for s in manifest['scene_attempts']}
    rows = []
    for path in sorted(p for p in expected if p.exists()):
        error = read(path).get('error', '')
        known = (error.rstrip().endswith('AssertionError: target_pose cannot be None for move action.')
                 and 'env.play_once()' in error and 'grasp_actor' in error)
        rows.append(dict(source=str(path), sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                         classification='BASE_EXPERT_NO_GRASP_POSE' if known else 'UNRESOLVED_TECHNICAL'))
    return dict(complete=bool(rows) and all(r['classification']=='BASE_EXPERT_NO_GRASP_POSE' for r in rows),
                base_expert_failures=len(rows), rows=rows,
                use='Exclude these original-scene failures from demonstration packing; not CF can_follow labels',
                original_errors_preserved=True)
