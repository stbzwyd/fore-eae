"""Exact new-round evaluation whitelist; original E0/E1 workers remain unchanged."""
import argparse,hashlib,json,subprocess
from pathlib import Path
HERE=Path(__file__).resolve().parent;ROOT=HERE.parent
CASES={'e4w002':('explore_e4_swappref_w002_s42_20261029','plain',1.),'cfgdrop10_plain':('explore_cfgdrop10_s42_20261029','plain',1.),'cfgdrop10_cfg15':('explore_cfgdrop10_s42_20261029','cfg',1.5),'bridgepos':('explore_bridgepos_s42_20261029','bridgepos',1.)}
SERVERS={'plain':HERE/'eae_serve.py','cfg':HERE/'explore_cfg_metadata_serve_20261027.py','bridgepos':ROOT/'training/exploration_round2_20261029/bridge_position_serve.py'}
def method(case):
 exp,service,scale=CASES[case];return dict(case=case,training_experiment=exp,service=service,guidance_scale=scale,server=str(SERVERS[service].relative_to(ROOT)),legacy_worker_unchanged=True,eval_noise_replicate=0,execute=25)
def server_ready(case):
 if CASES[case][1]!='bridgepos':return True
 p=ROOT/'training/exploration_round2_20261029/BRIDGE_SERVER_READY.json'
 if not p.exists():return False
 ready=json.loads(p.read_text())
 if ready.get('status')!='PASS':return False
 if ready.get('server_path')!=str(SERVERS['bridgepos']):raise ValueError('Position bridge server mapping changed')
 for path,sha in ready['source_sha256'].items():
  if hashlib.sha256(Path(path).read_bytes()).hexdigest()!=sha:raise ValueError('Frozen position server source changed: '+path)
 return True
class Proxy:
 def __init__(self,case):self.case=case
 def __getattr__(self,name):return getattr(subprocess,name)
 def Popen(self,argv,*args,**kwargs):
  argv=list(argv)
  if str(HERE/'eae_serve.py') in argv:
   i=argv.index(str(HERE/'eae_serve.py'));argv[i]=str(SERVERS[CASES[self.case][1]])
   if CASES[self.case][1]=='cfg':argv+=['--guidance-scale','1.5']
  return subprocess.Popen(argv,*args,**kwargs)
def main():
 p=argparse.ArgumentParser(add_help=False);p.add_argument('--mode',choices=('plan','run'),default='plan');p.add_argument('--case',choices=tuple(CASES),required=True);a,forward=p.parse_known_args()
 def value(flag):return forward[forward.index(flag)+1]
 name=value('--name');kind='e0' if value('--arm')=='step' else 'e1' if value('--arm')=='fixed' else None
 if name!=str(kind)+'_round220261029_'+a.case:raise ValueError('Exact authorized evaluation name required')
 if value('--replicate')!='0' or Path(value('--checkpoint')).parts[-2:]!=(CASES[a.case][0],'5000'):raise ValueError('Matched checkpoint/noise replicate required')
 if a.mode=='plan':print(json.dumps(dict(status='PLAN',gpu=False,writes=False,method=method(a.case),legacy_argv=forward)));return
 if not server_ready(a.case):raise ValueError('WAIT_POSITION_SERVER_READY')
 out=HERE/'results'/name;out.mkdir(parents=True,exist_ok=True);proof=out/'METHOD_SPEC.json';m=method(a.case)
 if proof.exists():
  if json.loads(proof.read_text())!=m:raise ValueError('Existing method identity differs')
 else:
  with proof.open('x') as f:json.dump(m,f,indent=2)
 import eae_launch
 eae_launch.subprocess=Proxy(a.case)
 import g4_eval_h20
 return g4_eval_h20.launch_eval(forward)
if __name__=='__main__':main()
