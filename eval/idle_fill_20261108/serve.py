"""Use the existing physical H20 OpenPI deployment; explicit model interface."""
from pathlib import Path
import argparse,json,runpy,socket,sys
E=Path(__file__).resolve().parents[2]
def main():
 p=argparse.ArgumentParser(add_help=False);p.add_argument('--route',choices=['plain','raw_prefix','bottleneck','s'],required=True);a,rest=p.parse_known_args()
 sys.path.insert(0,str(E/'training'))
 import eae_config
 if socket.gethostname().startswith('dsw-'):
  b=json.loads((E/'training/small_pilots_20261105/H20_BINDINGS.json').read_text());eae_config.POLICY=Path(b['policy_source']);eae_config.CONTROL=Path(b['control_root'])
  eae_config.prepare_imports()
 if a.route=='plain':
  sys.path.insert(0,str(E/'eval'));target=E/'eval/eae_serve.py'
 elif a.route=='s':
  target=E/'training/small_pilots_20261105/serve.py';sys.path.insert(0,str(target.parent))
  if '--arm' not in rest:rest+=['--arm','m2']
 else:
  target=E/'training/scaleup_20261104/serve_scale.py';sys.path.insert(0,str(target.parent))
  if '--interface' not in rest:rest+=['--interface',a.route]
 sys.argv=[str(target),*rest];runpy.run_path(str(target),run_name='__main__')
if __name__=='__main__':main()
