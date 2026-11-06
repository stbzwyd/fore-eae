"""Finite CPU checkpoint watcher; registers only6000/9000, never changes training."""
import copy,datetime,fcntl,json,os,pathlib,shlex,subprocess,time
E=pathlib.Path(__file__).resolve().parents[2];W=E/'validation/bn42_continue_20261106';R=W/'eval_runtime';ROOT=E/'checkpoints/pi05_aloha_full_base/bnext_20261106_fmonly_s42_to9000'
def read(p):return json.loads(p.read_text()) if p.exists() else {}
def put(p,v):
 p.parent.mkdir(exist_ok=True,parents=True);t=p.with_suffix('.tmp');t.write_text(json.dumps(v,indent=2)+'\n');t.replace(p)
def now():return datetime.datetime.now(datetime.timezone.utc).isoformat()
def register(step):
 prior=read(R/'MANIFEST.json');jobs=prior.get('jobs',[]);groups={}
 scale=read(E/'training/scaleup_20261104/runtime/CURRENT.json')
 hold=read(E/'training/scaleup_20261104/TRAINING_HOLD.json')
 reserve_a1003=hold.get('status')!='WAIT_USER_DECISION' and scale.get('phase') not in ['COMPLETE','TRAINING_COMPLETE']
 host='a100-2' if reserve_a1003 or scale.get('phase','').upper().startswith(('RUNNING','TRAINING')) else 'a100-3'
 templates=read(E/'validation/hard3_20261105/a100_runtime/MANIFEST.json')['jobs']
 clean=read(E/'validation/bn42_confirm_20261105/runtime/MANIFEST.json')['jobs']
 for kind,rep in ([('e1',0)] if step==6000 else [('e0',0),('e0',1),('e1',0)]):
  j=copy.deepcopy(next(x for x in clean if x['kind']==kind));name=f'bnext_20261106_{step}_{kind}_r{rep}'
  j.update(name=name,case=f'bn{step}',checkpoint=str(ROOT/str(step)),replicate=rep,service='craft',task_config='demo_clean',task=f'{step}_clean_{kind}',port_base=60100+(step//1000)*100+(rep*30)+(0 if kind=='e0' else 60),gpu_count=1,batch_id=f'bnext_20261106_{host}',sims_per_gpu=2)
  j['out']=str(R/'results'/name);jobs.append(j);groups[j['task']]=host
  if kind=='e1':j['observe_inputs']=True
 for t in ['beat_block_hammer','blocks_ranking_size','move_can_pot']:
  j=copy.deepcopy(next(x for x in templates if x['case']=='b0' and x['kind']=='e1' and x['tasks']==[t]));name=f'bnext_20261106_{step}_hard_{t}'
  j.update(name=name,case=f'bn{step}',checkpoint=str(ROOT/str(step)),service='craft',variant='check',ck_queries=4,task=f'{step}_hard_{t}',port_base=61900+(step//1000)*100+len(groups)*10,gpu_count=1,batch_id=f'bnext_20261106_{host}')
  j['out']=str(R/'results'/name);jobs.append(j);groups[j['task']]=host
  if host=='a100-2' and not any(x['name']==f'bnext_ref4000_hard_{t}_a1002' for x in jobs):
   ref=copy.deepcopy(j);ref.update(name=f'bnext_ref4000_hard_{t}_a1002',case='bn4000',checkpoint=str(E/'checkpoints/pi05_aloha_full_base/craft_20261101_obj14_fmonly_s42/4000'),task=f'ref4000_hard_{t}',port_base=j['port_base']+500);ref['out']=str(R/'results'/ref['name']);jobs.append(ref);groups[ref['task']]=host
 for k,h in groups.items():put(R/'groups'/k/'HOST.json',dict(host=h,utc=now(),reason='Per-checkpoint selected host; fallback hard4000 reference included on A100-2'))
 jobs=list({j['name']:j for j in jobs}.values())
 put(R/'MANIFEST.json',dict(jobs=jobs));terminal=R/'ALL_TERMINAL.json'
 if terminal.exists():terminal.rename(R/f'BEFORE_{step}_ALL_TERMINAL.json')
 cmd=['/usr/bin/python3','-B',str(E/'eval/bn42_continue_20261106/controller.py'),'--supervise']
 if host=='a100-3':
  with (W/f'controller_{step}.log').open('ab') as log:subprocess.Popen(cmd,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
 else:
  shell='nohup '+shlex.join(cmd)+' > '+shlex.quote(str(W/f'controller_{step}.log'))+' 2>&1 < /dev/null &'
  p=subprocess.run(['/home/yandong.wang/.local/bin/fore-remote',host,'--purpose','deploy','--command',shell],capture_output=True,text=True,timeout=40);p.check_returncode()
 put(W/f'REGISTERED_{step}.json',dict(step=step,host=host,names=[j['name'] for j in jobs if f'_{step}_' in j['name']],utc=now()))
def main():
 W.mkdir(exist_ok=True,parents=True)
 with (W/'watch.lock').open('a') as lock:
  fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
  for _ in range(7*24*60):
   for step in [6000,9000]:
    if (W/f'REGISTERED_{step}.json').exists():continue
    cp=ROOT/str(step)
    if all((cp/f).is_file() for f in ['_CHECKPOINT_METADATA','params/_METADATA','train_state/_METADATA']):
     try:register(step)
     except Exception as ex:put(W/f'ERROR_REGISTER_{step}.json',dict(error=repr(ex),utc=now()))
   put(W/'WATCH.json',dict(status='WAIT_CHECKPOINT_OR_EVALUATION',registered=[s for s in [6000,9000] if (W/f'REGISTERED_{s}.json').exists()],utc=now()))
   if (W/'REGISTERED_9000.json').exists() and (R/'ALL_TERMINAL.json').exists():return
   time.sleep(60)
if __name__=='__main__':main()
