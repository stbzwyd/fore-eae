"""Official randomized runtime over unchanged E0/E1 worker logic."""
from pathlib import Path
import sys,json
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'eval/hard8_20261104'))
from runtime import install_runtime,check_panels

def main():
 p=Path(sys.argv[sys.argv.index('--spec')+1]);spec=json.loads(p.read_text())
 check_panels(spec['scene_panel'],spec['tasks'])
 install_runtime(Path(spec['out'])/'hard_runtime')
 sys.path.insert(0,str(ROOT/'eval'))
 from ranking_diagnostics_20261106 import install as install_ranking_diagnostics
 install_ranking_diagnostics()
 if spec['arm']=='step':
  sys.path.insert(0,str(ROOT/'eval/a100_eval_20261030'))
  from step_eval_fixed_panel_20261031 import main as run
 else:
  from eae_run import main as run
 return run()
if __name__=='__main__':main()
