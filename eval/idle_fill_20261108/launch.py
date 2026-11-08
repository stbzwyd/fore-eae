"""Finite idle-fill jobs, physical shared outputs, inherited host-specific GPU lease."""
from pathlib import Path
import argparse,json,os,subprocess,sys
E=Path(__file__).resolve().parents[2]
def main():
 p=argparse.ArgumentParser();p.add_argument('--job',type=Path,required=True);p.add_argument('--gpus',required=True);p.add_argument('--sims-per-gpu',default='1');a=p.parse_args();j=json.loads(a.job.read_text())
 if j.get('kind')=='expert_repair':
  sys.path.insert(0,str(E/'eval'));import eae_launch
  env=eae_launch.sim_environment(eae_launch.clean_environment(),int(a.gpus));env['VK_ICD_FILENAMES']='/etc/vulkan/icd.d/nvidia_icd.json'
  fds=tuple(int(v)for v in os.environ.get('CRAFT_LOCK_FDS','').split(',')if v);env['CRAFT_LOCK_FDS']=os.environ.get('CRAFT_LOCK_FDS','')
  cmd=[str(eae_launch.SIM),'-B','-u',str(Path(__file__).with_name('expert_worker.py')),'--manifest',j['manifest'],'--output-root',j['output_root']]
  r=subprocess.run(cmd,env=env,pass_fds=fds)
  if r.returncode:raise SystemExit(r.returncode)
  assert json.loads((Path(j['out'])/'summary.json').read_text())['valid_complete'];return
 sys.path.insert(0,str(E/'eval/blank_pcs_20261106'));import launch as native
 sys.argv=[str(native.__file__),'--job',str(a.job),'--gpus',a.gpus,'--sims-per-gpu',a.sims_per_gpu];return native.main()
if __name__=='__main__':main()
