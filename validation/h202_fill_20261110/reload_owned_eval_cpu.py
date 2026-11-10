"""Reload only owned coverage/IOQ CPU queue children; GPU runners are retained."""
import importlib.util
from pathlib import Path
E = Path(__file__).resolve().parents[2]
p = E / 'validation/coverage_drain_20261109/reload_cpu_controllers.py'
s = importlib.util.spec_from_file_location('owned_cpu_reload', p)
m = importlib.util.module_from_spec(s)
s.loader.exec_module(m)
m.SCRIPTS = {str(E / 'eval/coverage_20261109/controller.py'), str(E / 'eval/ioq_20261109/controller.py')}
if __name__ == '__main__':
    m.main()
