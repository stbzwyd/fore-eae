DIGEST='536aaeb1790355e2f2381eff5fa973be0afd5dda51a1d302a3a7f1cd7f06e61e'
MANIFEST={'eval/craft_h20_20261101/s43_priority_20261104.py': '54835fd73b2fab15e840babdefba9e36d5afac978cefa25c344bd427efaad8e4', 'eval/craft_h20_20261101/controller_s43_priority_20261104.py': 'b992b83f69f1f337f9ef8b27c4e401c7706607479ff852e8a84d5005a03802f3', 'eval/craft_h20_20261101/check_s43_priority_cpu_20261104.py': '8376b8f79df40e73d8305c8c355a9a5a503b16942d862bab1cee302e561f9d90', 'eval/craft_h20_20261101/S43_PRIORITY_CPU_20261104.json': '479a0f2e5ed8ac93ce80d0996f3d04f7fc691c1a21020f9d65faab182c61e9e2', 'eval/craft_h20_20261101/S43_PRIORITY_DEPLOY_20261104.md': '2af7b2fc5c3fa3bff7b02eb38bd19aa648a9a3bb54792cd28d1d61dd035a7de9', 'validation/scaleup_20261104/early_eval_queue.py': '8199692d9eb2b0aa7b8d1c217a49ef3eb2b37c7ae0bff0e6719e05a21e9e8271'}
from pathlib import Path
import io,tarfile,hashlib,json,sys,os,signal,subprocess,time,fcntl
E=Path('/data/yandong.wang/workspace/fore/v2/runs/20261020_eae');C=E/'eval/craft_h20_20261101';S=Path('/data/yandong_claude_xfer/fore_eae');R=S/'validation/s43_priority_20261104';R.mkdir(parents=True,exist_ok=True);A=S/'validation/scaleup_20261104_early_h20'
sys.path.insert(0,str(C));import controller_r2 as old
raw=sys.stdin.buffer.read();assert hashlib.sha256(raw).hexdigest()==DIGEST
stamp=str(time.time_ns());(R/('source_'+stamp+'.tgz')).write_bytes(raw)
# Only the current CPU scheduler PIDs are eligible for this handoff.
k=old.read(C/'runtime/keeper.json');st=old.read(C/'runtime/state.json');early=old.read(A/'STARTED.json');es=old.read(A/'runtime/SUPERVISOR.json')
identities=[]
entries=[(early['owner']['pid'],E/'validation/scaleup_20261104/early_eval_queue.py','--supervise'),(st['pid'],C/'controller_r2.py','--run'),(es['child']['pid'],E/'validation/scaleup_20261104/early_eval_queue.py','--run')]
if k.get('pid') and old.identity(k['pid']):entries.insert(0,(k['pid'],C/'controller_r2.py','--supervise'))
else:
 guard=(C/'runtime/keeper.lock').open('a');fcntl.flock(guard,fcntl.LOCK_EX|fcntl.LOCK_NB);guard.close()
for pid,script,flag in entries:
 who=old.identity(pid,str(script));assert who and old.same(who) and str(script) in who['argv'] and flag in who['argv'],(pid,script)
 identities.append(who)
assert not list((A/'runtime/jobs').glob('*/*/STARTED.json')),'Early GPU job appeared; preserve and re-plan handoff'
old.atomic(R/('BEFORE_'+stamp+'.json'),dict(controllers=identities,state=st,keeper=k,early=early,early_supervisor=es))
with tarfile.open(fileobj=io.BytesIO(raw),mode='r:gz') as t:
 for m in t.getmembers():
  assert m.name in MANIFEST and m.isfile();value=t.extractfile(m).read();assert hashlib.sha256(value).hexdigest()==MANIFEST[m.name]
  target=E/m.name;target.parent.mkdir(parents=True,exist_ok=True)
  if target.exists() and target.read_bytes()!=value:
   assert m.name=='validation/scaleup_20261104/early_eval_queue.py'
   assert hashlib.sha256(target.read_bytes()).hexdigest()=='7b29a0618c913fbbcf84d433a2c5055ba1b4e0089db2340865d596a97d32c6a3'
   (R/('early_previous_'+stamp+'.py')).write_bytes(target.read_bytes())
  temp=target.with_name(target.name+'.priority_tmp');temp.write_bytes(value);temp.replace(target)
for who in identities:
 assert old.same(who);os.kill(who['pid'],signal.SIGTERM)
for i in range(50):
 if not any(old.same(who) for who in identities):break
 time.sleep(.1)
assert not any(old.same(who) for who in identities)
started=[]
for script,extra,label in [(C/'controller_s43_priority_20261104.py',[],'priority_keeper'),(E/'validation/scaleup_20261104/early_eval_queue.py',['--root',str(A),'--models',str(A/'DEPLOY_MODELS.json')],'early_keeper')]:
 cmd=['/usr/bin/python3','-u','-B',str(script),'--supervise',*extra];log=R/(label+'_'+stamp+'.log')
 with log.open('x')as f:p=subprocess.Popen(cmd,cwd=E,stdin=subprocess.DEVNULL,stdout=f,stderr=subprocess.STDOUT,start_new_session=True)
 time.sleep(1);assert p.poll() is None,log.read_text();started.append(dict(owner=old.identity(p.pid,str(script)),log=str(log),command=cmd))
 if label=='early_keeper':
  record=dict(status='SUPERVISOR_STARTED',owner={'pid':p.pid,'start_ticks':started[-1]['owner']['ticks']},command=cmd,log=str(log),utc=old.now())
  old.atomic(A/('STARTED_PRIORITY_'+stamp+'.json'),record);old.atomic(A/'STARTED.json',record)
receipt=dict(status='CPU_SCHEDULERS_REPLACED',utc=old.now(),prior_pids=[x['pid']for x in identities],started=started,source_sha256=MANIFEST,training_stopped=False,gpu_worker_stopped=False,gate=old.read(R/'GATE.json'))
old.atomic(R/('DEPLOY_'+stamp+'.json'),receipt);print(json.dumps(receipt))