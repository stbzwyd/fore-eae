"""Hard-dev8 launcher: original policy services, new hard SIM worker entry.

Does not edit eae_launch/step_eval/eae_run. Both simulation entry names point
to the hard worker; their runtime consistently selects demo_randomized.
"""
import argparse
import importlib.util
import json
from pathlib import Path
import socket
import sys

HERE = Path(__file__).resolve().parent
E = HERE.parents[1]
SHARED = Path('/data/yandong_claude_xfer/fore_eae')
HOST = 'dsw-256313-7c5577578f-l44qk'


def route(path, target):
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.is_symlink() or path.exists():
        if path.resolve() != target.resolve(): raise ValueError('Existing source route differs: '+str(path))
    else:
        path.symlink_to(target, target_is_directory=target.is_dir())


def main():
    p=argparse.ArgumentParser();p.add_argument('--job',type=Path,required=True)
    p.add_argument('--gpu',type=int,required=True);p.add_argument('--plan',action='store_true')
    a=p.parse_args();job=json.loads(a.job.read_text());out=Path(job['out']).resolve()
    out.relative_to(SHARED)
    if job.get('task_config') != 'demo_randomized': raise ValueError('Hard job must explicitly select demo_randomized')
    if job['kind'] not in ('e0','e1'): raise ValueError('Only E0 and E1 policy jobs are supported')
    if a.plan:
        print(json.dumps(dict(status='PLAN',kind=job['kind'],task_config=job['task_config'],gpu=a.gpu,
            shared_output=str(out),simulation_worker=str(HERE/'worker.py'),gpu_started=False)))
        return
    if socket.gethostname()!=HOST:raise RuntimeError('Hard8 is H20-4 only')
    sources=out.parent.parent/'.hard_sources'
    route(sources/'eae_run.py',HERE/'worker.py')
    route(sources/'step_eval.py',HERE/'worker.py')
    route(sources/'craft_h20_20261101',E/'eval/craft_h20_20261101')
    sys.path.insert(0,str(E/'eval'))
    import eae_launch
    original_path=eae_launch.Path
    eae_launch.Path=lambda value,*args:(out.parent.parent/'cache'
        if str(value)=='/tmp/eae_eval_cache' else original_path(value,*args))
    spec=importlib.util.spec_from_file_location('hard8_mature_launch_adapter',E/'validation/scaleup_20261104/launch_eval.py')
    adapter=importlib.util.module_from_spec(spec);spec.loader.exec_module(adapter)
    # This adapter constructs both SIM entry paths under EV. Its policy service
    # subdirectory is a read-only route to the same previously used snapshot.
    adapter.EV=sources
    return adapter.main()


if __name__=='__main__':main()
