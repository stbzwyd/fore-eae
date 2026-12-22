"""NEW service injection into the unchanged H20 E0/E1 launcher."""
import argparse
import json
from pathlib import Path
import subprocess
import sys

HERE=Path(__file__).resolve().parent

class BridgeProxy:
    def __getattr__(self,name):return getattr(subprocess,name)
    def Popen(self,argv,*args,**kwargs):
        argv=[str(HERE/'explore_e1_bridge_serve_20261027.py') if str(x)==str(HERE/'eae_serve.py') else x for x in argv]
        return subprocess.Popen(argv,*args,**kwargs)

def main():
    p=argparse.ArgumentParser(add_help=False)
    p.add_argument('--mode',choices=('plan','run'),default='plan')
    p.add_argument('--service',choices=('plain','bridge','cfg'),required=True)
    p.add_argument('--guidance-scale',type=float,default=1.5)
    a,forward=p.parse_known_args()
    if '--name' not in forward:raise ValueError('Explicit new evaluation name is required')
    name=forward[forward.index('--name')+1]
    if Path(name).name!=name or not ('explore20261027_' in name or name.startswith('explore_e5_cfg_')):
        raise ValueError('Use the new exploration result namespace')
    server={'plain':'eae_serve.py','bridge':'explore_e1_bridge_serve_20261027.py','cfg':'explore_cfg_serve_20261027.py'}[a.service]
    method=dict(service=a.service,server=server,legacy_worker_unchanged=True)
    if a.service=='cfg':method.update(guidance_scale=a.guidance_scale,null_instruction='',guided_dims=14)
    if a.mode=='plan':print(json.dumps(dict(status='PLAN',gpu=False,writes=False,method=method,legacy_argv=forward),indent=2));return
    out=HERE/'results'/name;out.mkdir(parents=True,exist_ok=True);proof=out/'METHOD_SPEC.json'
    if proof.exists():
        if json.loads(proof.read_text())!=method:raise ValueError('Method changed for existing result namespace')
    else:
        with proof.open('x') as f:json.dump(method,f,indent=2)
    import eae_launch
    if a.service=='bridge':eae_launch.subprocess=BridgeProxy()
    elif a.service=='cfg':
        from explore_cfg_launch_20261027 import SubprocessProxy
        eae_launch.subprocess=SubprocessProxy(a.guidance_scale)
    import g4_eval_h20
    return g4_eval_h20.launch_eval(forward)

if __name__=='__main__':main()
