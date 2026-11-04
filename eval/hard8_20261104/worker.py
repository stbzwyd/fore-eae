"""E0/E1 hard wrapper; action/noise/control and the existing E0 criteria are unchanged."""
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from runtime import E, check_panels, install_runtime


def main():
    path = Path(sys.argv[sys.argv.index('--spec') + 1])
    spec = json.loads(path.read_text())
    check_panels(spec['scene_panel'], spec['tasks'])
    sys.path.insert(0, str(E / 'eval'))
    shard = sys.argv[sys.argv.index('--shard') + 1]
    install_runtime(Path(spec['out']) / 'runtime' / ('hard_config_shard' + shard))
    if spec['arm'] == 'step':
        import step_eval
        return step_eval.main()
    import eae_run
    return eae_run.main()


if __name__ == '__main__':
    main()
