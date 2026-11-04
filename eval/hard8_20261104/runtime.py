"""Process-local RoboTwin randomized adapter. Frozen official files stay unchanged."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import sys
import time

HERE = Path(__file__).resolve().parent
E = HERE.parents[1]
FORE = next(p for p in E.parents if p.name == 'fore')
ROBOTWIN = FORE / 'benchmarks/RoboTwin2'
TASK_CONFIG = 'demo_randomized'
CONFIG = ROBOTWIN / 'env_cfg/task_config' / (TASK_CONFIG + '.yml')
OFFICIAL = E.parent / '20261019_pi05_control_confirmation/evaluation/checkpoint030000_all50'
SCALE = E / 'validation/scaleup_20261104'


def artifact_sha(path):
    # A new file on the shared filesystem can momentarily read empty just after
    # close. One bounded reread suffices; never record an empty expert digest.
    data = Path(path).read_bytes()
    if not data:
        time.sleep(0.1)
        data = Path(path).read_bytes()
    if not data:
        raise IOError(f'Completed artifact is empty: {path}')
    return hashlib.sha256(data).hexdigest()


def provenance():
    return dict(environment_protocol='robotwin2_demo_randomized_hard8_v1',
                task_config=TASK_CONFIG, task_config_sha256=artifact_sha(CONFIG),
                standard_instruction_source='official demo_randomized eval_instruction=unseen',
                step_instruction_source='step_captions from this randomized scene expert',
                source_workers_modified=False)


def annotate(value):
    return dict(value, **provenance()) if isinstance(value, dict) else value


def wrap_task_loader(loader, receipt_dir=None):
    def load(usr_args):
        args, name = loader(dict(usr_args, task_config=TASK_CONFIG))
        assert args['task_config'] == TASK_CONFIG
        assert args['eval_instruction'] == 'unseen'
        settings = args['domain_randomization']
        assert settings['random_background'] and settings['cluttered_table'] and settings['random_light']
        if receipt_dir is not None:
            path = Path(receipt_dir) / (usr_args['task_name'] + '.json')
            path.parent.mkdir(parents=True, exist_ok=True)
            actual = {key: args.get(key) for key in ('task_name', 'task_config', 'eval_instruction',
                      'domain_randomization', 'camera', 'embodiment')}
            value = annotate(dict(actual_task_args=actual, runtime='official_pi05_robotwin2'))
            path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n')
        return args, name
    load._hard8_task_loader = True
    return load


def install_runtime(receipt_dir=None):
    """Call only in the SIM worker, before unchanged worker calls load_runtime."""
    for path in (E / 'eval', OFFICIAL):
        if str(path) not in sys.path:
            sys.path.insert(0, str(path))
    import run_native
    if getattr(run_native.load_runtime, '_hard8_runtime', False):
        return
    original = run_native.load_runtime
    def load_runtime(mode):
        ev, video, official = original(mode)
        if not getattr(official.load_task_args, '_hard8_task_loader', False):
            official.load_task_args = wrap_task_loader(official.load_task_args, receipt_dir)
        return ev, video, official
    load_runtime._hard8_runtime = True
    run_native.load_runtime = load_runtime
    import eae_run
    original_atomic = eae_run.atomic
    eae_run.atomic = lambda path, value: original_atomic(path, annotate(value))


def check_panels(root, tasks):
    root = Path(root)
    identity = provenance()
    for task in tasks:
        value = json.loads((root / f'{task}.json').read_text())
        assert value.get('complete'), f'incomplete hard scene panel: {task}'
        for key in ('environment_protocol', 'task_config', 'task_config_sha256'):
            assert value.get(key) == identity[key], f'{task}: mismatched {key}; clean panels cannot be reused'


def load_module(name, path):
    import importlib.util
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module
