"""Authorized 8-GPU recovery; keep the obj14 recipe and add leaf diagnostics."""
import argparse
import hashlib
import importlib.util
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
PREVIOUS = ROOT / 'training/craft_20261101_objective_fix'
spec = importlib.util.spec_from_file_location('craft_obj14_recovery_base', PREVIOUS/'launch.py')
previous = importlib.util.module_from_spec(spec)
spec.loader.exec_module(previous)
NAMES = dict(previous.NAMES)


def verify():
    previous.verify()
    if 'claude-craft-nan-decision-20261102' not in (ROOT/'docs/G4_PROGRESS.md').read_text():
        raise RuntimeError('Missing direct 8-GPU authorization')
    proof = json.loads((HERE/'RECOVERY_ACCEPTANCE.json').read_text())
    if proof['status'] != 'PASS':
        raise RuntimeError('Leaf guard CPU verification incomplete')
    for name, digest in proof['source_sha256'].items():
        if hashlib.sha256((ROOT/name).read_bytes()).hexdigest() != digest:
            raise RuntimeError('Recovery dependency changed: '+name)


def build_launcher():
    original = previous.build_launcher(single=False)
    old_import = original.eae_config.import_script
    sys.path.insert(0, str(HERE))
    from leaf_guard import install

    def import_script(name):
        trainer = old_import(name)
        return install(trainer) if name == 'train' else trainer

    original.eae_config.import_script = import_script
    return original


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--mode', choices=['inspect', 'train'], default='inspect')
    p.add_argument('--stage', choices=list(NAMES), default='full')
    p.add_argument('--smoke', type=int, choices=[0, 50], default=0)
    p.add_argument('--aux-samples', type=int, choices=[8, 16], default=16)
    a = p.parse_args()
    if a.mode == 'train':
        verify()
    return build_launcher().main()


if __name__ == '__main__':
    main()
