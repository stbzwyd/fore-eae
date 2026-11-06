"""Use unchanged seeded expert and frozen E0 workers on A100."""
import argparse,sys,os,json,importlib.util
from pathlib import Path
E=Path(__file__).resolve().parents[2];S=E/'validation/scaleup_20261104'
def main():
 p=argparse.ArgumentParser();p.add_argument('kind',choices=['scene','feasibility','e0']);p.add_argument('--task');p.add_argument('--scene-root',type=Path);p.add_argument('--output',type=Path);p.add_argument('--job',type=Path);p.add_argument('--gpu',type=int);a=p.parse_args()
 sys.path[:0]=[str(S),str(E/'eval'),str(E/'eval/craft_h20_20261101')]
 if a.kind=='e0':
  sys.argv=[str(S/'launch_eval.py'),'--job',str(a.job),'--gpu',str(a.gpu)]
  import launch_eval;return launch_eval.main()
 R=E.parents[2]/'benchmarks/RoboTwin2';sys.path[:0]=[str(R),str(R/'scripts')];os.chdir(R)
 if os.environ.get('FORE_SCENE_LOG_DIR'):
  import logging
  original=logging.FileHandler
  class SharedSceneLog(original):
   def __init__(self,filename,*args,**kw):
    if str(filename)=='/tmp/robosuite.log' or 'checkpoint030000_all50/logs/' in str(filename):
     target=Path(os.environ['FORE_SCENE_LOG_DIR']);target.mkdir(exist_ok=True,parents=True);filename=target/Path(filename).name
    super().__init__(filename,*args,**kw)
  logging.FileHandler=SharedSceneLog
 if a.kind=='scene':
  import generate_eval_scenes as g
  return g.worker(argparse.Namespace(root=a.scene_root,task=a.task))
 sys.argv=[str(S/'cf_feasibility_worker.py'),'--scene-root',str(a.scene_root),'--output',str(a.output),'--task',a.task]
 import cf_feasibility_worker as f;return f.main()
if __name__=='__main__':raise SystemExit(main())
