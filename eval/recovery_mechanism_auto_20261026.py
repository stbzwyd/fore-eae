"""CPU-only, once-per-contract mechanism reports after complete measured E0 inputs."""
import argparse
import datetime as dt
import fcntl
import hashlib
import json
import os
from pathlib import Path
import socket
import subprocess
import sys

ROOT=Path(__file__).resolve().parents[1]
BASE=ROOT/'validation/recovery_live_20261026'
HOST='dsw-256313-7c5577578f-l44qk'
SIM=ROOT.parents[2]/'benchmarks/envs/robotwin-sim/bin/python'
JOBS={
 'mechanism_s43':dict(kind='pair',runs={'ctrl_s43':'e0_g4ctrls43_dev8','ctrlpcc_s43':'e0_g4ctrlpccns03s43_dev8'}),
 'interaction_s42':dict(kind='interaction',runs={'ctrl':'e0h20_s3ctrl_dev8','ctrlpcc':'e0_g4ctrlpccns03s42_dev8','v2':'e0h20_s3v2_dev8','v2pcc':'e0_g4v2pccns03s42_dev8'}),
 'interaction_s43':dict(kind='interaction',runs={'ctrl':'e0_g4ctrls43_dev8','ctrlpcc':'e0_g4ctrlpccns03s43_dev8','v2':'e0_g4v2s43_dev8','v2pcc':'e0_g4v2pccns03s43_dev8'}),
}
TASKS=('beat_block_hammer','blocks_ranking_size','click_alarmclock','click_bell','handover_block','move_can_pot','move_pillbottle_pad','move_stapler_pad')
HELPERS=('e0_v11.py','s3_e0_compare.py','s3_motion_follow.py','s3_object_audit.py','step_e0_report.py',
         'cf_expert_report.py','cf_expert.py','eae_launch.py','eae_run.py','step_annotate.py','step_captions.py')

def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def now():return dt.datetime.now(dt.timezone.utc).isoformat()
def atomic(p,v):
 p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);tmp=p.with_name(p.name+'.tmp')
 with tmp.open('w') as f:json.dump(v,f,indent=2,allow_nan=False);f.write('\n');f.flush();os.fsync(f.fileno())
 os.replace(tmp,p)
def complete(names):
 for name in names:
  root=ROOT/'eval/results'/name
  try:summary=json.loads((root/'summary.json').read_text())
  except (OSError,ValueError):return False
  if summary.get('complete') is not True or summary.get('episodes')!=160 or summary.get('expected')!=160 or len(list(root.glob('*/episode*/result.json')))!=160:return False
  paths=sorted(root.glob('*/episode*/result.json'))
  if {(p.parent.parent.name,p.parent.name) for p in paths}!={(task,f'episode{episode:03d}') for task in TASKS for episode in range(20)}:return False
  for path in paths:
   try:value=json.loads(path.read_text())
   except (OSError,ValueError):return False
   if (value.get('task'),value.get('episode'))!=(path.parent.parent.name,int(path.parent.name[7:])):return False
   if not value.get('skipped') and not value.get('rollouts'):return False
   if any(not (path.parent/f"step{row['step']}_{row['condition']}.npz").is_file() for row in value.get('rollouts',[])):return False
 return True
def submit(bundle):
 if socket.gethostname()!=HOST:raise RuntimeError('analysis authorized only on exact H20-4')
 result={}
 for name,job in JOBS.items():
  directory=BASE/'remote_jobs'/name;directory.mkdir(parents=True,exist_ok=True)
  with (directory/'launch.lock').open('a+') as lock:
   fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
   receipt=directory/'receipt.json';launch=directory/'launch.json'
   if receipt.exists():result[name]=json.loads(receipt.read_text());continue
   if launch.exists():result[name]=dict(status='WAIT_CPU_SUBMISSION_REVIEW',launch=json.loads(launch.read_text()));continue
   if not complete(job['runs'].values()):result[name]=dict(status='WAITING_DATA');continue
   manifest=json.loads((bundle/'source.json').read_text())
   for path,digest in manifest['files'].items():
    if sha(ROOT/path)!=digest:raise RuntimeError('analysis source differs: '+path)
   record=dict(status='SUBMITTING',utc=now(),bundle=str(bundle),source_manifest_sha256=sha(bundle/'source.json'))
   atomic(launch,record)
   with (directory/'runner.log').open('x') as log:
    child=subprocess.Popen(['python3','-u',str(Path(__file__).resolve()),'--execute',name,'--bundle',str(bundle)],
      stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,start_new_session=True,
      env=dict(os.environ,CUDA_VISIBLE_DEVICES='',JAX_PLATFORMS='cpu',OMP_NUM_THREADS='2',OPENBLAS_NUM_THREADS='1',PYTHONDONTWRITEBYTECODE='1'))
   record.update(pid=child.pid);atomic(launch,record);result[name]=dict(status='SUBMITTED',pid=child.pid)
 return result
def execute(name,bundle):
 if socket.gethostname()!=HOST:raise RuntimeError('wrong analysis host')
 job=JOBS[name];directory=BASE/'remote_jobs'/name
 with (directory/'execution.lock').open('a+') as lock:
  fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
  if (directory/'receipt.json').exists():return
  atomic(directory/'receipt.json',dict(status='RUNNING',pid=os.getpid(),utc=now()))
  try:
   manifest=json.loads((bundle/'source.json').read_text())
   for relative,digest in manifest['files'].items():
    if sha(ROOT/relative)!=digest:raise RuntimeError('source binding differs: '+relative)
   if not complete(job['runs'].values()):raise RuntimeError('WAITING_DATA: measured results became incomplete')
   stamp=dt.datetime.now(dt.timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ')
   output=BASE/'analysis_outputs'/(name+'_'+stamp);output.mkdir(parents=True,exist_ok=False)
   collected=output/'source';analyzed=output/'analysis'
   commands=[[str(SIM),str(bundle/'collect_e0_metrics.py'),'--root',str(ROOT),'--out',str(collected)]]
   for run in job['runs'].values():commands[0]+=['--run',run]
   if job['kind']=='pair':
    command=[str(SIM),str(bundle/'analyze_ready_pair.py'),'--source',str(collected),'--out',str(analyzed)]
   else:command=[str(SIM),str(bundle/'interaction_analyze.py'),'--source',str(collected),'--out',str(analyzed),'--seed',name[-3:]]
   for role,run in job['runs'].items():command+=['--model',role+'='+run]
   commands.append(command)
   for i,command in enumerate(commands):
    with (output/(str(i)+'.stdout')).open('x') as stdout,(output/(str(i)+'.stderr')).open('x') as stderr:
     result=subprocess.run(command,stdout=stdout,stderr=stderr,timeout=3600)
    if result.returncode:raise RuntimeError('CPU analysis command failed; inspect '+str(output))
    if i==0:
     data=json.loads((collected/'manifest.json').read_text())
     if any(info['diagnostics']['missing_npz'] or info['diagnostics']['empty_traces'] for info in data['runs'].values()):raise RuntimeError('WAITING_DATA: incomplete saved traces')
   for relative,digest in manifest['files'].items():
    if sha(ROOT/relative)!=digest:raise RuntimeError('source changed during analysis')
   artifacts={str(p.relative_to(output)):dict(bytes=p.stat().st_size,sha256=sha(p)) for p in output.rglob('*') if p.is_file()}
   value=dict(status='COMPLETE_MECHANISM' if job['kind']=='pair' else 'COMPLETE_INTERACTION',
      utc=now(),output=str(output),source_manifest_sha256=sha(bundle/'source.json'),artifacts=artifacts,
      descriptive_only=True,primary_preregistered_verdict=False)
  except Exception as error:value=dict(status='WAITING_DATA' if str(error).startswith('WAITING_DATA:') else 'WAIT_PROTOCOL_REVIEW',utc=now(),error=str(error))
  atomic(directory/'receipt.json',value)

def main():
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--bundle',type=Path,required=True);p.add_argument('--execute',choices=JOBS);a=p.parse_args()
 if a.execute:execute(a.execute,a.bundle)
 else:print(json.dumps(submit(a.bundle)))
if __name__=='__main__':main()
