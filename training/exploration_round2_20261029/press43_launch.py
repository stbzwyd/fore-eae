"""Reuse the exact completed press42 recipe, changing only seed and experiment name."""
import argparse,hashlib,importlib.util,json,os,re,sys
from pathlib import Path
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[1]
NAME='motiona100_20261029_v2_push_press_s43'
DATA=ROOT/'training/cf_demos/dev8_ep0_29_plus_push_press_20261027_v1'
SOURCE=ROOT/'training/bridge_s43_20261027/seed_entry.py'
def module():
 spec=importlib.util.spec_from_file_location('frozen_press42_recipe',SOURCE);m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);return m
def data_check():
 p=ROOT/'training/bridge_s43_20261027/PRESS_PRIORITY.json';ready=json.loads(p.read_text())
 assert ready['status']=='READY' and Path(ready['data_path'])==DATA
 for key in ['data_ready_marker','final_manifest']:
  row=ready[key];assert hashlib.sha256(Path(row['path']).read_bytes()).hexdigest()==row['sha256']
 marker=json.loads((DATA/'DATA_READY.json').read_text());assert marker['verified'] and marker['total_frames']==83600 and marker['total_segments']==1687
 for n,v in marker['files'].items():
  p=DATA/n;s=p.stat();assert [s.st_size,s.st_mtime_ns]==[v['size'],v['mtime_ns']],str(p)
 return marker
def plan(exp,smoke):
 m=module();_,base=m.baseline_source()
 if smoke:base+=['--smoke-steps','50']
 old=m.transform(base,'press','motiona100_20261027_v2_push_press_s42',DATA)
 new=list(old);new[new.index('--seed')+1]='43';new[new.index('--exp-name')+1]=exp
 return dict(status='PLAN',gpu=False,writes=False,arm='press43',seed=43,steps=5000,smoke_steps=50 if smoke else 0,original_press42_argv=old,actual_argv=new,permitted_changes=['seed','experiment name'],data_path=str(DATA),fresh_B0=True)
def main():
 p=argparse.ArgumentParser();p.add_argument('--mode',choices=['plan','train'],default='plan');p.add_argument('--exp-name',default=NAME);p.add_argument('--smoke-steps',type=int,choices=[0,50],default=0);a=p.parse_args()
 if not re.fullmatch(re.escape(NAME)+r'(?:_smoke50)?(?:_retry[123])?',a.exp_name):p.error('Only the authorized press43 identity or bounded retry is supported')
 data_check();v=plan(a.exp_name,a.smoke_steps)
 if a.mode=='plan':print(json.dumps(v,indent=2));return
 for key in list(os.environ):
  if key.startswith('EAE_CF_'):os.environ.pop(key)
 m=module();original=m.transform
 def transform(args,arm,exp,data=None):
  out=original(args,arm,exp,data);out[out.index('--seed')+1]='43';return out
 m.transform=transform;m.NAMES['press']=NAME
 return m.main(['--mode','train','--arm','press','--exp-name',a.exp_name,'--data-path',str(DATA)]+(['--smoke-steps','50'] if a.smoke_steps else []))
if __name__=='__main__':main()
