import datetime,hashlib,importlib.util,json,os,signal,subprocess,time
from pathlib import Path
H=Path(__file__).resolve().parent;E=H.parents[1];D=E/'validation/status_20261031/queue_fixed_panel';spec=importlib.util.spec_from_file_location('c',H/'controller_r4.py');c=importlib.util.module_from_spec(spec);spec.loader.exec_module(c)
def exclusive(p,v):
 with p.open('x') as f:json.dump(v,f,indent=2);f.write('\n')
def strictsame(a):
 b=c.ident(a['pid']);return b and b['state']!='Z' and all(a[k]==b[k] for k in ['ticks','uid','argv'])
assert c.read(D/'CPU_ACCEPTANCE.json')['status']=='PASS_CPU_ONLY';old=c.read(H/'runtime/keeper_r4.json');keeper=c.ident(old['pid']);controller=old['processes']['controller'];assert str(H/'keeper_r4.py') in keeper['argv'] and strictsame(controller)
assert str(H/'controller_r3.py') in controller['argv'];current=c.read(H/'CURRENT.json');state=c.read(H/'runtime/state.json');live=[r['runner'] for r in state['jobs'].values() if r['status']=='RUNNING'];assert all(c.same(v) for v in live)
registry=H/'queue_revision_20261031_r1.json';manifest=c.read(registry);pointer=dict(registry=str(registry),sha256=hashlib.sha256(registry.read_bytes()).hexdigest(),created_utc=c.now(),reason='fixed expert-cache E0 repair; approved FM42CFG counterpart; defer main_rest for four tweaks')
stamp=datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%dT%H%M%SZ');pre=dict(utc=c.now(),old_keeper=keeper,old_controller=controller,old_current=current,old_state=state,preserve_gpu_runners=live,new_pointer=pointer)
exclusive(D/f'PRE_TAKEOVER_{stamp}.json',pre);exclusive(H/f'CURRENT.before_fixedpanel.{stamp}.json',current)
for proc in [keeper,controller]:
 assert strictsame(proc);os.kill(proc['pid'],signal.SIGTERM);time.sleep(.3)
assert not strictsame(keeper) and not strictsame(controller)
assert all(c.same(v) for v in live)
c.atomic(H/'QUEUE_REVISION_CURRENT.json',pointer)
with (H/'runtime'/f'keeper_r5_{stamp}.log').open('x') as log:
 p=subprocess.Popen(['setsid','nohup','/usr/bin/python3','-B','-u',str(H/'keeper_r5.py')],cwd=E,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,env=dict(os.environ,OMP_NUM_THREADS='8'))
current.update(manifest=str(registry),original_frozen_manifest=str(H/'manifest.frozen.json'),queue_revision_pointer=str(H/'QUEUE_REVISION_CURRENT.json'),registered_jobs=len(manifest['jobs']),active_jobs=sum(not j.get('queue_disabled') for j in manifest['jobs']),active_keeper=str(H/'runtime/keeper_r5.json'),cpu_guardian_revision='keeper_r5_controller_r4',e0_repair_plan=str(H/'E0_REPAIR_COMPOSITE_PLAN.json'),scheduler_policy=str(H/'SCHEDULER_POLICY_20261031.json'),updated_utc=c.now(),takeover_receipt=str(D/f'PRE_TAKEOVER_{stamp}.json'))
c.atomic(H/'CURRENT.json',current);exclusive(D/f'TAKEOVER_STARTED_{stamp}.json',dict(utc=c.now(),keeper_pid=p.pid,current=current,all_original_gpu_runners_unchanged=True))
print(json.dumps(dict(status='STARTED',keeper_pid=p.pid,existing_gpu_runners_preserved=len(live),registry=str(registry))))
