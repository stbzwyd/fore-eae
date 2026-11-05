"""A reused baseline must terminate without launching another evaluator."""
import importlib.util
import json
from pathlib import Path
import tempfile

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location('local_pilot_controller', HERE/'controller.py')
controller = importlib.util.module_from_spec(spec)
spec.loader.exec_module(controller)
with tempfile.TemporaryDirectory() as directory:
    root = Path(directory)
    controller.HERE = root
    controller.WORK = root/'runtime'
    controller.write(root/'MANIFEST.json', dict(batch='fixture', jobs=[dict(name='reused')]))
    controller.write(controller.WORK/'jobs/reused/TERMINAL.json', dict(status='REUSED_EXISTING', source='preserved'))
    def forbid_launch(*args, **kwargs):
        raise AssertionError('A reused baseline must never restart')
    controller.subprocess.Popen = forbid_launch
    controller.run()
    value = controller.read(controller.WORK/'ALL_TERMINAL.json')
    assert value['jobs']['reused']['status'] == 'REUSED_EXISTING'
print(json.dumps(dict(status='PASS', reused_baseline_does_not_restart=True, gpu_jobs_started=0)))
