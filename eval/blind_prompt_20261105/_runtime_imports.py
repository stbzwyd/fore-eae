"""Keep the scheduler's queue.py from shadowing Python's standard library."""
import importlib.util
from pathlib import Path
import sys
import sysconfig


def prepare():
    existing = sys.modules.get('queue')
    standard = Path(sysconfig.get_path('stdlib'))/'queue.py'
    if existing is not None and Path(getattr(existing, '__file__', '')).resolve() == standard.resolve():
        return existing
    spec = importlib.util.spec_from_file_location('queue', standard)
    module = importlib.util.module_from_spec(spec)
    sys.modules['queue'] = module
    try:
        spec.loader.exec_module(module)
    except BaseException:
        if existing is None:
            sys.modules.pop('queue', None)
        else:
            sys.modules['queue'] = existing
        raise
    return module
