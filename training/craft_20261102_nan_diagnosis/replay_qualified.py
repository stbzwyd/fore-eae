"""Same two-step replay, with explicit leaf-vs-metric failure classification."""
import os
os.environ.update(JAX_PLATFORMS='cuda,cpu',OMP_NUM_THREADS='4',OPENBLAS_NUM_THREADS='1',
    XLA_PYTHON_CLIENT_PREALLOCATE='false',XLA_PYTHON_CLIENT_ALLOCATOR='platform')
from pathlib import Path
import runpy,sys
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'training'))
import eae_config
eae_config.prepare_imports()
import probe_qualified
probe_qualified.install()
runpy.run_path(str(Path(__file__).with_name('replay_two_steps.py')),run_name='__main__')
