"""New CRAFT E0/full-task launcher adapter; legacy launcher files stay frozen."""
from pathlib import Path
import importlib.util
import sys

HERE=Path(__file__).resolve().parent


def main():
    path=HERE/'a100_eval_20261030/launch_r3.py'
    sys.path.insert(0,str(path.parent))
    spec=importlib.util.spec_from_file_location('craft_batch_launcher',path)
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    module.SERVERS['craft']=HERE/'craft_serve_20261031.py'
    return module.main()


if __name__=='__main__':main()
