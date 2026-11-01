"""Versioned memory repair launcher; preserve the accepted original launcher."""
import dataclasses
import os
import sys
import hashlib
import importlib.util
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
SINGLE = '--smoke' in sys.argv and sys.argv[sys.argv.index('--smoke')+1] == '20'
if SINGLE:
    os.environ['JAX_PLATFORMS']='cuda,cpu'
    os.environ['XLA_PYTHON_CLIENT_ALLOCATOR']='platform'
spec = importlib.util.spec_from_file_location('craft_original_launcher', HERE.parent/'launch.py')
original = importlib.util.module_from_spec(spec)
spec.loader.exec_module(original)
from craft_memory_20261101 import CraftMemoryConfig
from craft_serial_grad_20261101 import install

native_configure = original.configure
native_import_script = original.eae_config.import_script
def configure(*args, **kwargs):
    cfg = native_configure(*args, **kwargs)
    return dataclasses.replace(cfg, model=CraftMemoryConfig(**dataclasses.asdict(cfg.model)))

def import_script(name):
    module = native_import_script(name)
    if name != 'train':return module
    if SINGLE:
        from craft_staged_train_20261101 import install as install_staged
        module=install_staged(module)
    else:
        module=install(module)
    from craft_progress_20261101 import install as install_progress
    return install_progress(module)

def verify():
    proof = json.loads((HERE/'CPU_ACCEPTANCE.json').read_text())
    if proof['status'] != 'PASS' or len(proof['contracts']) != 8:
        raise RuntimeError('Memory repair CPU acceptance is incomplete')
    for name, digest in proof['source_sha256'].items():
        if hashlib.sha256((ROOT/name).read_bytes()).hexdigest() != digest:
            raise RuntimeError('Memory repair source changed: '+name)

if __name__ == '__main__':
    verify()
    import jax
    jax.config.update('jax_compilation_cache_dir',str(HERE/'jax_cache'))
    original.configure = configure
    original.eae_config.import_script = import_script
    original.main()
