"""Generate/freeze hard expert panels using the existing scaleup scene pipeline."""
import argparse
from pathlib import Path
import socket
import sys

from runtime import E, HERE, SCALE, annotate, artifact_sha, install_runtime, load_module


def configured_generator():
    for path in (SCALE, E / 'eval'):
        if str(path) not in sys.path:
            sys.path.insert(0, str(path))
    generator = load_module('_hard8_scene_generator', SCALE / 'generate_eval_scenes.py')
    generator.HERE = HERE
    generator.sha = artifact_sha
    generator.__file__ = str(HERE / 'generate.py')
    atomic, write = generator.atomic, generator.write
    generator.atomic = lambda path, value: atomic(path, annotate(value))
    generator.write = lambda path, value: write(path, annotate(value))
    return generator


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command', choices=['task', 'worker', 'freeze'])
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--task')
    parser.add_argument('--tasks')
    parser.add_argument('--gpu', type=int)
    args = parser.parse_args()
    args.root = args.root.resolve()
    if args.command in ('task', 'worker') and not args.task:
        parser.error('task/worker needs --task')
    if args.command == 'task' and args.gpu is None:
        parser.error('task needs --gpu')
    generator = configured_generator()
    if args.command == 'worker':
        install_runtime(args.root / 'runtime' / args.task / 'hard_config')
    if args.command == 'task':
        import eae_launch
        sim = eae_launch.sim_environment
        def environment(env, gpu):
            result = sim(env, gpu)
            cache = args.root / 'runtime' / args.task / 'cache'
            cache.mkdir(parents=True, exist_ok=True)
            result.update(TMPDIR=str(cache), NUMBA_CACHE_DIR=str(cache), MPLCONFIGDIR=str(cache))
            if socket.gethostname().startswith('dsw-'):
                result['VK_ICD_FILENAMES'] = '/etc/vulkan/icd.d/nvidia_icd.json'
            return result
        eae_launch.sim_environment = environment
    return {'task': generator.launch, 'worker': generator.worker, 'freeze': generator.freeze}[args.command](args)


if __name__ == '__main__':
    sys.exit(main())
