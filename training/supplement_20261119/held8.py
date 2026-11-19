"""Apply the frozen held8 r0 E0 protocol to a final wrist or matched control checkpoint."""
import argparse
import hashlib
import importlib.util
import json
from pathlib import Path
import subprocess
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
CONTRACT = HERE / 'EVAL_CONTRACT.json'
LAUNCHER = ROOT / 'validation/scaleup_20261104/launch_eval.py'
SUP_SERVICE = HERE / 'supplement_serve.py'


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def plan(arm, task, checkpoint, out):
    held = json.loads(CONTRACT.read_bytes())['held8']
    source = Path(held['descriptors'][task]['expanded_bn'])
    original = json.loads(source.read_bytes())
    checkpoint = checkpoint.resolve()
    if checkpoint.name != '3000' or checkpoint.parent.name != 'wrist_supplement_20261119_'+arm:
        raise ValueError(f'Expected final 3000-step checkpoint of {arm}, received {checkpoint}')
    if (original['replicate'] != 0 or original['tasks'] != [task] or original['episodes'] != list(range(20))
            or original['service'] != 'scale' or original['interface'] != 'bottleneck' or original['kind'] != 'e0'):
        raise ValueError(f'Incompatible historical held8 cell {source}')
    binding = original['expert_panel']
    if (digest(Path(binding['manifest'])) != binding['manifest_sha256']
            or digest(Path(original['scene_manifest'])) != original['scene_manifest_sha256']):
        raise ValueError(f'Scene/expert manifest mismatch for {task}')
    name = f'held8_{arm}_{task}_r0'
    job = dict(original, checkpoint=str(checkpoint), name=name, out=str(out.resolve()/name), case=arm)
    service = SUP_SERVICE if arm == 'sup_s42' else HERE.parent/'scaleup_20261104/serve_scale.py'
    info = dict(frozen_descriptor=str(source), descriptor_sha256=digest(source), policy_service=str(service),
                policy_service_sha256=digest(service), frozen_runner=str(LAUNCHER), runner_sha256=digest(LAUNCHER))
    return job, info


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--arm', choices=('sup_s42','ctrl_s42'), required=True)
    parser.add_argument('--task', required=True)
    parser.add_argument('--gpu', required=True, type=int, choices=range(8))
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True, help='Root for named per-task result directories')
    parser.add_argument('--plan', action='store_true')
    args = parser.parse_args()
    job, info = plan(args.arm, args.task, args.checkpoint, args.out)
    if args.plan:
        print(json.dumps(dict(**info, job=job), indent=2))
        return
    output = Path(job['out'])
    output.mkdir(parents=True, exist_ok=True)
    descriptor = output/'HELD8_JOB.json'
    for path, content in ((descriptor, job), (output/'HELD8_SOURCE.json', info)):
        if path.exists():
            if json.loads(path.read_text()) != content:
                raise ValueError(f'Existing run used different settings: {path}')
        else:
            path.write_text(json.dumps(content, indent=2)+'\n')

    spec = importlib.util.spec_from_file_location('supplement_frozen_held8', LAUNCHER)
    launcher = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(launcher)
    if args.arm == 'sup_s42':
        # launch_eval passes the same server argv as in the historical run. Route
        # only its policy subprocess. The expert copies, noise and workers are unchanged.
        class PolicyRouting:
            def __getattr__(self, name):
                return getattr(subprocess, name)

            def Popen(self, argv, *other, **kwargs):
                command = list(map(str, argv))
                matches = [i for i,v in enumerate(command) if Path(v).name == 'eae_serve.py']
                if matches:
                    if len(matches) != 1:
                        raise ValueError(f'Ambiguous policy command {command}')
                    idx = command.index('--interface')
                    if command[idx+1] != 'bottleneck':
                        raise ValueError(f'Unexpected policy interface {command}')
                    command[matches[0]] = str(SUP_SERVICE)
                    del command[idx:idx+2]
                return subprocess.Popen(command, *other, **kwargs)
        launcher.subprocess = PolicyRouting()
    sys.argv = [str(LAUNCHER), '--job', str(descriptor), '--gpu', str(args.gpu)]
    return launcher.main()


if __name__ == '__main__':
    raise SystemExit(main())
