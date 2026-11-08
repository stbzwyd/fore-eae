"""Retry only the seven frozen clock cases with missing grasp pose classified as planning failure."""
from pathlib import Path
import argparse,hashlib,importlib.util,json,sys
E=Path(__file__).resolve().parents[2]
def main():
 p=argparse.ArgumentParser();p.add_argument('--manifest',type=Path,required=True);p.add_argument('--output-root',type=Path,required=True);a=p.parse_args();manifest=json.loads(a.manifest.read_text());source=E/'eval/variant_expand_20261031/craft_worker_r4.py'
 assert hashlib.sha256(source.read_bytes()).hexdigest()==manifest['source_worker_sha256']
 sys.path[:0]=[str(source.parent),str(E/'eval')];spec=importlib.util.spec_from_file_location('idlefill_expert_repair',source);m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);native=m.expert
 def expert(env,task,arm,monitor,directory):
  old=env.get_grasp_pose
  def pose(*args,**kwargs):
   value=old(*args,**kwargs)
   if value is None:raise m.NoGraspCandidate('Native get_grasp_pose returned no feasible candidate')
   return value
  env.get_grasp_pose=pose
  try:return native(env,task,arm,monitor,directory)
  finally:env.get_grasp_pose=old
 m.expert=expert;m.E=a.output_root
 sys.argv=[str(source),'--manifest',str(a.manifest),'--phase','expert','--model','expert'];return m.main()
if __name__=='__main__':main()
