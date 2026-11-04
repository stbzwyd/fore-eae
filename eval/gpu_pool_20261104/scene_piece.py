"""One durable expert candidate, using the unchanged seeded scene generator.

Yield only after the original worker has closed the simulator and persisted
progress. The final invocation writes the original COMPLETE/panel artifacts.
No candidate, qualification, seed, action, or expert cache contents are changed.
"""
import argparse
import importlib.util
import os
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
E = Path(os.environ.get('FORE_POOL_SOURCE_E', str(HERE.parents[1]))).resolve()
SCALE = E/'validation/scaleup_20261104'
HARD = E/'eval/hard8_20261104'


class CandidatePersisted(Exception):
    pass


def install_boundary(generator, root, task):
    path = root/'runtime'/task/'progress.json'
    before = generator.read(path, {}) or {}
    first = before.get('next_index', 0)
    original = generator.atomic

    def atomic(p, value):
        original(p, value)
        # Technical failures persist the unchanged next_index and still raise
        # their real exception. Only a finished candidate yields successfully.
        if Path(p) == path and value.get('next_index', first) > first:
            raise CandidatePersisted()

    generator.atomic = atomic


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--campaign', choices=['early', 'hard'], required=True)
    p.add_argument('--root', type=Path, required=True)
    p.add_argument('--task', required=True)
    a = p.parse_args(); a.root = a.root.resolve()
    # This dedicated simulation process only creates shared scene artifacts.
    # NFS has neither ACL support nor a common group for UID1016/UID1017.
    # Do not change the supervisor's mask or chmod source/checkpoint trees.
    os.umask(0)
    sys.path.insert(0, str(SCALE)); sys.path.insert(0, str(E/'eval'))
    # The native generator imports envs before load_runtime installs RoboTwin.
    # Supply the same official tree explicitly on newly provisioned nodes.
    fore = next(parent for parent in E.parents if parent.name == 'fore')
    robotwin = fore/'benchmarks/RoboTwin2'
    # NVRTC rejects long TMPDIR names; keep each worker's real NFS temp path
    # short, isolated and under the user's canonical FORE root.
    import socket
    if socket.gethostname().startswith('dsw-'):
        shared = Path(os.environ.get('FORE_POOL_SHARED_ROOT', str(fore/'h20_shared_20261104')))
        short_tmp = shared/'tmp'/socket.gethostname().split('-')[1]/str(os.getpid())
        short_tmp.mkdir(parents=True, exist_ok=True)
        for key in ('TMPDIR', 'TMP', 'TEMP'):
            os.environ[key] = str(short_tmp)
    sys.path[:0] = [str(robotwin), str(robotwin/'scripts')]
    os.chdir(robotwin)  # RoboTwin envs resolves its asset catalog during import.
    if a.campaign == 'hard':
        sys.path.insert(0, str(HARD))
        from generate import configured_generator
        from runtime import install_runtime
        generator = configured_generator()
        install_runtime(a.root/'runtime'/a.task/'hard_config')
    else:
        spec = importlib.util.spec_from_file_location('_pool_scene_generator', SCALE/'generate_eval_scenes.py')
        generator = importlib.util.module_from_spec(spec); spec.loader.exec_module(generator)
    install_boundary(generator, a.root, a.task)
    try:
        return generator.worker(a)
    except CandidatePersisted:
        return 0


if __name__ == '__main__':
    raise SystemExit(main())
