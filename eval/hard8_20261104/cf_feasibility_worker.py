"""Same frozen hard starts and existing arm/object feasibility checker."""
from pathlib import Path
import sys

from runtime import E, SCALE, check_panels, install_runtime, load_module


def main():
    scene_root = Path(sys.argv[sys.argv.index('--scene-root') + 1])
    task = sys.argv[sys.argv.index('--task') + 1]
    check_panels(scene_root / 'panels', [task])
    sys.path[:0] = [str(SCALE), str(E / 'eval'), str(E / 'eval/craft_h20_20261101')]
    output = Path(sys.argv[sys.argv.index('--output') + 1])
    install_runtime(output / 'runtime' / 'hard_config' / task)
    module = load_module('_hard8_cf_feasibility', SCALE / 'cf_feasibility_worker.py')
    return module.main()


if __name__ == '__main__':
    main()
