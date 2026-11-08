"""Explicit raw-prefix P server; never infer architecture from checkpoint name."""
from pathlib import Path
import argparse,runpy,sys
E=Path(__file__).resolve().parents[2]
def main():
 p=argparse.ArgumentParser(add_help=False);p.add_argument('--hard-service',choices=['pilot','craft','plain'],required=True);a,rest=p.parse_known_args()
 if a.hard_service=='pilot':
  target=E/'training/scaleup_20261104/serve_scale.py';sys.path.insert(0,str(target.parent));sys.argv=[str(target),*rest,'--interface','raw_prefix'];runpy.run_path(str(target),run_name='__main__')
 else:
  sys.path.insert(0,str(E/'training'));sys.path.insert(0,str(E/'eval/craft_h20_20261101'))
  from isolated_boot import run
  sys.argv=[sys.argv[0],*rest];run(craft=a.hard_service=='craft')
if __name__=='__main__':main()
