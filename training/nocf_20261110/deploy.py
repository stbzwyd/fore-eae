"""Deploy only this new wrapper using the existing authenticated transfer."""
import importlib.util
from pathlib import Path
HERE=Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location('nocf_deploy_existing',HERE.parent/'coverage_20261109/deploy.py')
m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
m.HERE=HERE
if __name__=='__main__':m.main()
