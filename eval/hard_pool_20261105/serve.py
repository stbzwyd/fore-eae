"""Original isolated FM/bottleneck services using physical shared assets."""
from pathlib import Path
import sys,argparse,socket
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'training'))
sys.path.insert(0,str(ROOT/'eval/craft_h20_20261101'))
sys.path.insert(0,str(ROOT/'training/small_pilots_20261105/openpi_source/packages/openpi-client/src'))
import eae_config
from isolated_boot import run
if __name__=='__main__':
 p=argparse.ArgumentParser(add_help=False);p.add_argument('--hard-service',choices=['plain','craft','pilot'],required=True)
 a,rest=p.parse_known_args();sys.argv=[sys.argv[0],*rest]
 if not socket.gethostname().startswith('deepx-a100-'):
  eae_config.CONTROL=Path('/data/yandong.wang/workspace/fore/h20_shared_20261104')
 if a.hard_service=='pilot':
  sys.path.insert(0,str(ROOT/'training/small_pilots_20261105'))
  from serve import main as pilot_main
  sys.argv[1:1]=['--arm','m2']
  pilot_main()
 else:
  run(craft=a.hard_service=='craft')
