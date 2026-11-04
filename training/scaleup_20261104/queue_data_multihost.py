"""A100-3 data queue entry: only CF chunks switch to the shared claim pool."""
from pathlib import Path
import importlib.util

HERE = Path(__file__).resolve().parent


def configure():
    spec = importlib.util.spec_from_file_location('scale_data_multihost_native', HERE/'queue_data.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    old = str(HERE/'collect_cf.py')
    new = str(HERE/'collect_cf_multihost.py')
    module.STAGES = [(label, [new if token == old else token for token in command]
                     + (['--wait-for-peers'] if label == 'cf' else []))
                     for label, command in module.STAGES]
    # Native supervisor starts Path(__file__): keep its restarts on this wrapper.
    module.__file__ = str(Path(__file__).resolve())
    return module


def main():
    import argparse
    import json
    import traceback
    module = configure()
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group()
    group.add_argument('--run', action='store_true')
    group.add_argument('--supervise', action='store_true')
    args = parser.parse_args()
    if args.supervise:
        return module.supervise()
    if args.run:
        try:
            return module.run()
        except Exception:
            error = traceback.format_exc()
            active = any(module.q.alive(module.read(p).get('owner', {}))
                         for p in (module.RUNTIME/'jobs').glob('*/*/STARTED.json'))
            if not active:
                module.stop_owned_runs()
                module.drain(False, False)
            module.q.state('RECOVERABLE_CONTROLLER' if active else 'NEEDS_ATTENTION', error=error)
            module.progress('扩大数据共享领取队列异常，原件保留：\n```\n'+error+'\n```')
            raise
    print(json.dumps(dict(status='PREPARED_NOT_STARTED', prior=str(module.PRIOR),
                          runtime=str(module.RUNTIME), stages=module.STAGES,
                          changed_stage='cf only', source_queue_unchanged=True,
                          background_entry='queue_data_multihost.py --supervise'), indent=2))


if __name__ == '__main__':
    main()
