"""New matched cmdchan dev batch over the existing native H20 controller."""
import argparse
import importlib.util
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
ROOT = Path('/data/yandong.wang/workspace/fore/v2/runs/20261020_eae')
OLD = ROOT/'eval/craft_h20_20261101'
BATCH = 'h20_cmdchan_dev_20261103'
sys.path.insert(0, str(OLD))
spec = importlib.util.spec_from_file_location('cmdchan_native_controller', OLD/'controller_r2.py')
m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
m.HERE = HERE; m.ROOT = ROOT; m.WORK = HERE/'runtime'
m.RUNNER = HERE/'runner_r2.py'; m.__file__ = str(Path(__file__))
old_atomic, old_resources = m.atomic, m.resources


def atomic(path, value):
    if Path(path) == m.WORK/'state.json': value = dict(value, batch_id=BATCH)
    return old_atomic(path, value)


def jobs_and_phase2():
    registry = m.read(HERE/'REGISTRY.json')
    state = m.read(m.WORK/'state.json')
    e0 = [j for j in registry['jobs'] if j['kind'] == 'e0']
    done = all(state.get('jobs', {}).get(j['name'], {}).get('status') in ('COMPLETE', 'FAILED') for j in e0)
    return (registry['jobs'] if done else e0), dict(selection_complete=done)


m.atomic = atomic
m.jobs_and_phase2 = jobs_and_phase2
# The GPU0 diagnostic is complete; keep GPUs1/2 for existing CRAFT jobs.
m.resources = lambda state: [g for g in old_resources(state) if g in (0, 3, 4, 5, 6, 7)]
if __name__ == '__main__':
    p = argparse.ArgumentParser(); p.add_argument('--run', action='store_true'); p.add_argument('--supervise', action='store_true')
    a = p.parse_args(); raise SystemExit(m.supervise() if a.supervise else m.run())
