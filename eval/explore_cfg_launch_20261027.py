"""Inject NEW CFG service into the unchanged E0/E1 launcher. Default is PLAN."""
import argparse
import importlib.util
import json
import math
from pathlib import Path
import subprocess
import sys

HERE=Path(__file__).resolve().parent


class SubprocessProxy:
    def __init__(self,scale):self.scale=scale
    def __getattr__(self,name):return getattr(subprocess,name)
    def Popen(self,argv,*args,**kwargs):
        argv=list(argv)
        for i,item in enumerate(argv):
            if str(item)==str(HERE/'eae_serve.py'):
                argv[i]=str(HERE/'explore_cfg_serve_20261027.py')
                argv+=['--guidance-scale',str(self.scale)]
                break
        return subprocess.Popen(argv,*args,**kwargs)


def main():
    p=argparse.ArgumentParser(description=__doc__,add_help=False)
    p.add_argument('--mode',choices=('plan','run'),default='plan')
    p.add_argument('--guidance-scale',type=float,default=1.5)
    a,forward=p.parse_known_args()
    if not math.isfinite(a.guidance_scale) or a.guidance_scale<0:p.error('Invalid guidance scale')
    if '--name' not in forward:p.error('A fresh --name explore_e5_cfg_* is required')
    name=forward[forward.index('--name')+1]
    if Path(name).name!=name or not name.startswith('explore_e5_cfg_'):p.error('Use a new explore_e5_cfg_* name')
    spec=dict(method='language_cfg',guidance_scale=a.guidance_scale,null_instruction='',
        guided_dims=14,server='explore_cfg_serve_20261027.py',legacy_worker_unchanged=True)
    if a.mode=='plan':
        print(json.dumps(dict(status='PLAN',writes=False,gpu=False,network=False,method=spec,legacy_argv=forward),indent=2));return
    out=HERE/'results'/name;out.mkdir(parents=True,exist_ok=True)
    path=out/'METHOD_SPEC.json'
    if path.exists():
        if json.loads(path.read_text())!=spec:raise ValueError('CFG setting changed; use a new name')
    else:
        with path.open('x') as f:json.dump(spec,f,indent=2)
    module_spec=importlib.util.spec_from_file_location('cfg_unchanged_eval_launcher',HERE/'eae_launch.py')
    module=importlib.util.module_from_spec(module_spec);module_spec.loader.exec_module(module)
    module.subprocess=SubprocessProxy(a.guidance_scale)
    sys.argv=[str(HERE/'eae_launch.py')]+forward
    return module.main()


if __name__=='__main__':main()
