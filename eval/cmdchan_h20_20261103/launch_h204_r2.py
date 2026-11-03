"""Use frozen native evaluation, with cmdchan service and shared write paths."""
import importlib.util
import json
from pathlib import Path
import subprocess
import sys

ROOT = Path('/data/yandong.wang/workspace/fore/v2/runs/20261020_eae')
SHARED = Path('/data/yandong_claude_xfer/fore_eae')
OLD = ROOT/'eval/craft_h20_20261101'
sys.path.insert(0, str(OLD))
spec = importlib.util.spec_from_file_location('cmdchan_native_launcher', OLD/'launch_h204_r2.py')
m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
m.SERVERS = dict(m.SERVERS, channel=ROOT/'training/cmdchan_20261103/cmdchan_serve.py',
                 plain=ROOT/'eval/eae_serve.py')


class SharedTemporarySubprocess:
    def __getattr__(self, name): return getattr(subprocess, name)
    def Popen(self, argv, *args, **kwargs):
        env = kwargs.get('env')
        if env is not None and env.get('TMPDIR', '').startswith('/tmp/eae_eval_cache/'):
            suffix = Path(env['TMPDIR']).relative_to('/tmp/eae_eval_cache')
            cache = SHARED/'cache/eae_eval'/suffix; cache.mkdir(parents=True, exist_ok=True)
            kwargs['env'] = dict(env, TMPDIR=str(cache), NUMBA_CACHE_DIR=str(cache), MPLCONFIGDIR=str(cache),
                                 JAX_COMPILATION_CACHE_DIR=str(SHARED/'cache/jax'))
        return subprocess.Popen(argv, *args, **kwargs)


m.subprocess = SharedTemporarySubprocess()
if __name__ == '__main__':
    job = json.loads(Path(sys.argv[sys.argv.index('--job')+1]).read_text())
    logical = ROOT/'eval/results'/job['name']
    physical = SHARED/'eval/results'/job['name']
    if logical.resolve() != physical.resolve(): raise RuntimeError('Shared result route missing')
    m.main()
