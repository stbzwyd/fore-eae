"""Explicit scale interface over the frozen hard/E0 evaluation protocol."""
from pathlib import Path
import argparse,runpy,sys
E=Path(__file__).resolve().parents[2]
def main():
 p=argparse.ArgumentParser(add_help=False);p.add_argument('--hard-service',required=True,choices=['scale']);p.add_argument('--interface',required=True,choices=['raw_prefix','bottleneck']);a,rest=p.parse_known_args()
 target=E/'training/scaleup_20261104/serve_scale.py';sys.path.insert(0,str(target.parent));sys.argv=[str(target),*rest,'--interface',a.interface];runpy.run_path(str(target),run_name='__main__')
if __name__=='__main__':main()
