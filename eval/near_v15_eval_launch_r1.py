"""NEW finite-branch service injection into unchanged native fixed E1."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
HERE = ROOT / 'eval'
MODEL = ROOT / 'training/fore_official_v15_20261027'


def method_spec(phase, checkpoint):
    if phase not in ('FM', 'AUX', 'FS'):
        raise ValueError('Unknown fixed near-v15 phase')
    names = ('server_near_v15_r2.py', 'restore_config_r2.py', 'model.py')
    return dict(protocol='near_v15_fixed_E1_r1', phase=phase,
        checkpoint=str(Path(checkpoint).resolve()),
        server=str(MODEL / names[0]), legacy_worker_unchanged=True,
        external_foresight_monitor=False, internal_action_conditioning=phase == 'FS',
        source_sha256={str(MODEL / n): hashlib.sha256((MODEL / n).read_bytes()).hexdigest()
                       for n in names})


class ServiceProxy:
    def __init__(self, phase):
        self.phase = phase

    def __getattr__(self, name):
        return getattr(subprocess, name)

    def Popen(self, argv, *args, **kwargs):
        command = list(map(str, argv))
        old = str(HERE / 'eae_serve.py')
        if old in command:
            command[command.index(old)] = str(MODEL / 'server_near_v15_r2.py')
            command += ['--mode', 'serve', '--phase', self.phase, '--num-steps', '10']
        return subprocess.Popen(command, *args, **kwargs)


def validate_forward(forward):
    def arg(name):
        if forward.count(name) != 1:
            raise ValueError('Exactly one explicit ' + name + ' required')
        return forward[forward.index(name) + 1]
    name = arg('--name')
    if Path(name).name != name or not name.startswith('e1_nearv15_20261027_'):
        raise ValueError('Use the new finite-branch result namespace')
    for key, value in {'--variant':'base', '--arm':'fixed', '--execute':'25',
                       '--replicate':'0', '--tasks':'@dev_8.txt', '--episodes':'0-19',
                       '--sims-per-gpu':'2'}.items():
        if arg(key) != value:
            raise ValueError('Native matched E1 contract differs: ' + key)
    gpus = [int(x) for x in arg('--gpus').split(',')]
    if not gpus or len(gpus) != len(set(gpus)) or not set(gpus) <= {4, 5, 7}:
        raise ValueError('This branch uses only idle H203 GPU4/5/7')
    forbidden = {'--conditions', '--scene-panel', '--candidates', '--select',
                 '--expert-source', '--budget-min', '--thresholds', '--rate'}
    if forbidden.intersection(forward):
        raise ValueError('This branch changes no fixed-E1 sampling or scene panel')
    arg('--port-base')
    return name, arg('--checkpoint')


def main(argv=None):
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument('--mode', choices=('plan', 'run'), default='plan')
    parser.add_argument('--phase', choices=('FM', 'AUX', 'FS'), required=True)
    args, forward = parser.parse_known_args(argv)
    name, checkpoint = validate_forward(forward)
    method = method_spec(args.phase, checkpoint)
    if args.mode == 'plan':
        print(json.dumps(dict(status='PLAN', gpu=False, writes=False,
                              method=method, native_argv=forward), indent=2))
        return
    output = HERE / 'results' / name
    output.mkdir(parents=True, exist_ok=True)
    proof = output / 'METHOD_SPEC.json'
    if proof.exists():
        if json.loads(proof.read_text()) != method:
            raise ValueError('Immutable near-v15 method/phase/checkpoint changed')
    else:
        with proof.open('x') as stream:
            json.dump(method, stream, indent=2)
            stream.write('\n')
    import eae_launch
    eae_launch.subprocess = ServiceProxy(args.phase)
    import g4_eval_h20
    return g4_eval_h20.launch_eval(forward)


if __name__ == '__main__':
    main()
