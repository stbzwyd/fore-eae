"""New adapter over mature E1 launch: physical outputs and language wrapper."""
import argparse
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys

from _runtime_imports import prepare
prepare()

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
PHYSICAL=Path('/data/yandong.wang/workspace/fore/h20_shared_20261104/eval/results')


def main():
    p=argparse.ArgumentParser();p.add_argument('--job',type=Path,required=True);p.add_argument('--gpus',required=True);p.add_argument('--sims-per-gpu',type=int,default=2);a=p.parse_args()
    job=json.loads(a.job.read_text())
    if job['model_group']!='blind_'+job['model'] or job['condition'] not in ('original','empty','wrong'):raise ValueError('Not a layer4 job')
    if Path(job['out'])!=PHYSICAL/job['name']:raise ValueError('New outputs must be physical shared /data')
    out=Path(job['out']);out.mkdir(parents=True,exist_ok=True)
    (out/'BLIND_JOB.json').write_text(json.dumps(job,indent=2)+'\n')
    spec=importlib.util.spec_from_file_location('_blind_native_launch',ROOT/'eval/craft_h20_20261101/launch_h204_r2.py')
    native=importlib.util.module_from_spec(spec);spec.loader.exec_module(native)
    native.SERVERS.update(plain=HERE/'serve.py',craft=HERE/'serve.py')
    native.SERVICE_ARGS.update(plain=[],craft=['--blind-craft'])
    def route_outputs(_job, launcher):
        source=launcher.HERE
        class LaunchRoot(os.PathLike):
            def __fspath__(self):return os.fspath(source)
            def __truediv__(self,name):return PHYSICAL if name=='results' else source/name
        launcher.HERE=LaunchRoot()
    native.route_small_pilot_outputs=route_outputs
    class ProcessProxy:
        def __getattr__(self,name):return getattr(subprocess,name)
        def Popen(self,argv,*args,**kwargs):
            argv=list(argv)
            if str(ROOT/'eval/eae_run.py') in argv:
                argv[argv.index(str(ROOT/'eval/eae_run.py'))]=str(HERE/'worker.py')
                argv+=['--prompt-manifest',job['prompt_manifest'],'--prompt-condition',job['condition']]
            return subprocess.Popen(argv,*args,**kwargs)
    native.subprocess=ProcessProxy()
    sys.argv=[str(HERE/'launch.py'),'--job',str(a.job),'--gpus',a.gpus,'--sims-per-gpu',str(a.sims_per_gpu)]
    native.main()


if __name__=='__main__':
    try: main()
    except BlockingIOError:
        # A different approved queue took the idle GPU between snapshots.
        # This is a resource wait, not a failed scientific evaluation.
        raise SystemExit(75)
