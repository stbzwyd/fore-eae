from pathlib import Path
import datetime,json,subprocess,shlex,fcntl,os,argparse
E=Path('/data/yandong.wang/workspace/fore/v2/runs/20261020_eae')
script='''from pathlib import Path
import json,datetime,subprocess,os,fcntl
E=Path('/home/yandong.wang/a100root/data/yandong.wang/workspace/fore/v2/runs/20261020_eae')
S=Path('/data/yandong.wang/workspace/fore/h20_shared_20261104')
W=S/'training/small_pilots_20261105/runtime_h20'
def read(p):
 try:return json.loads(Path(p).read_text())
 except (OSError,ValueError):return {}
out={'utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),'e1':{},'pilots':{},'gpu_processes':[]}
for model in ['fm42','control42','control43']:
 name='bnsdev_20261104_bns43_'+model+'_e1_r0';root=E/'eval/results'/name
 rows=[]
 for p in sorted(root.glob('*/episode*/result.json')):
  r=read(p); rows.append(dict(task=r.get('task',p.parent.parent.name),episode=r.get('episode'),seed=r.get('seed'),complete=r.get('complete'),success=r.get('success'),skipped=r.get('skipped')))
 out['e1'][name]={'summary':read(root/'summary.json'),'rows':rows}
for p in sorted((W/'nodes').glob('h20-*/CURRENT.json')):out['pilots'][p.parent.name]=read(p)
for arm in ['p','c','moda','s']:
 v={'owner':read(W/'arms'/arm/'OWNER.json'),'terminal':read(W/'arms'/arm/'TERMINAL.json'),'started':[]}
 for p in (W/'arms'/arm/'jobs').glob('*/STARTED.json'):v['started'].append(read(p))
 lock=W/'claims'/f'{arm}.lock'
 if lock.exists():
  try:
   with lock.open('a') as f:fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB);v['claim_locked']=False
  except BlockingIOError:v['claim_locked']=True
 else:v['claim_locked']=False
 out.setdefault('arms',{})[arm]=v
out['gpu']=subprocess.check_output(['nvidia-smi','--query-gpu=index,uuid,memory.total,memory.used,utilization.gpu','--format=csv,noheader,nounits'],text=True)
out['compute_apps']=subprocess.check_output(['nvidia-smi','--query-compute-apps=pid,gpu_uuid,used_memory','--format=csv,noheader,nounits'],text=True)
for line in out['compute_apps'].splitlines():
 try:
  pid=int(line.split(',')[0]);p=Path('/proc',str(pid));out['gpu_processes'].append({'pid':pid,'uid':p.stat().st_uid,'argv':p.joinpath('cmdline').read_bytes().decode().split('\\0')[:-1]})
 except (OSError,ValueError):out['gpu_processes'].append({'pid':pid,'visible_in_container':False})
print(json.dumps(out))
'''
D=E/'validation/live_status_20261105_0614';D.mkdir(exist_ok=True)
p=argparse.ArgumentParser();p.add_argument('--output',default='H20.json');args=p.parse_args();assert Path(args.output).name==args.output
r=subprocess.run(['/home/yandong.wang/.local/bin/fore-remote','h20-4','--purpose','status','--command',shlex.join(['/usr/bin/python3','-B','-c',script])],capture_output=True,text=True,timeout=90)
(D/'H20_FETCH.stderr').write_text(r.stderr)
if r.returncode:raise SystemExit(r.stderr or r.stdout)
v=json.loads(r.stdout)
models=list(v['e1']);valid={m:{(x['task'],x['episode'],x['seed']):x for x in v['e1'][m]['rows'] if x['complete'] and not x.get('skipped')}for m in models}
keys=set.intersection(*(set(valid[m]) for m in models)); paired={'common':len(keys),'successes':{m:sum(valid[m][k]['success'] for k in keys)for m in models},'by_task':{}}
for t in sorted({k[0]for k in keys}):
 ks=[k for k in keys if k[0]==t];paired['by_task'][t]={'n':len(ks),'successes':{m:sum(valid[m][k]['success'] for k in ks)for m in models}}
paired['wins_losses_vs_fm']={}
for m in models[1:]:
 paired['wins_losses_vs_fm'][m]={'wins':sum(valid[m][k]['success'] and not valid[models[0]][k]['success']for k in keys),'losses':sum(valid[models[0]][k]['success'] and not valid[m][k]['success']for k in keys)}
v['paired']=paired
v['pairwise_vs_fm']={}
for model in models[1:]:
 kk=set(valid[models[0]])&set(valid[model]);win=sum(valid[model][k]['success'] and not valid[models[0]][k]['success']for k in kk);loss=sum(valid[models[0]][k]['success'] and not valid[model][k]['success']for k in kk)
 v['pairwise_vs_fm'][model]={'common':len(kk),'baseline_successes':sum(valid[models[0]][k]['success']for k in kk),'method_successes':sum(valid[model][k]['success']for k in kk),'wins':win,'losses':loss,'delta_pp':100*(win-loss)/len(kk)}
(D/args.output).write_text(json.dumps(v,indent=2)+'\n')
print(json.dumps({'utc':v['utc'],'paired':paired,'summaries':{m:v['e1'][m]['summary']for m in models},'arms':v['arms'],'gpu':v['gpu']},ensure_ascii=False))
