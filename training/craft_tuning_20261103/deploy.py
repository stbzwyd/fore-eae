"""Replace only queue supervision; adopt the existing full trainer unchanged."""
import hashlib,importlib.util,json,os,signal,subprocess,time
from pathlib import Path
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[1];RUNTIME=ROOT/'training/craft_20261102_gpu_recovery/runtime'
spec=importlib.util.spec_from_file_location('approved_craft_queue',HERE/'queue_tuning.py');m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
m.launcher.verify()
if json.loads((HERE/'CONFIG_ACCEPTANCE.json').read_text())['status']!='PASS':raise RuntimeError('Configuration mismatch not resolved')
def identity(pid):
 p=Path('/proc',str(pid));v=m.q.identity(pid);v.update(uid=p.stat().st_uid,argv=p.joinpath('cmdline').read_bytes().decode().split('\0')[:-1]);return v
current=json.loads((RUNTIME/'CURRENT.json').read_text());sup=json.loads((RUNTIME/'SUPERVISOR.json').read_text())
if current['phase']!='ADOPTING_full_gpu1':raise RuntimeError('Expected controller-only adoption phase')
trainer=json.loads((RUNTIME/'jobs/full_gpu1/TRAINER_PID.json').read_text());trainer_identity=identity(trainer['pid']);runner=identity(current['child']['pid'])
assert m.q.alive(current['child']) and trainer_identity['argv']==trainer['argv']
if (RUNTIME/'jobs/control_gpu1/STARTED.json').exists():raise RuntimeError('Control already started; cannot alter its budget')
who=[identity(sup['owner']['pid']),identity(sup['child']['pid'])]
old=ROOT/'training/craft_20261102_gpu_recovery/queue_gpu.py'
for r,mode in zip(who,['--supervise','--run']):
 assert r['uid']==os.getuid() and r['argv'][-2:]==[str(old),mode]
 assert r['start_ticks']==sup['owner' if mode=='--supervise' else 'child']['start_ticks']
proof=json.loads((ROOT/'training/craft_20261102_gpu_recovery/RECOVERY_ACCEPTANCE.json').read_text())
source={name:hashlib.sha256((ROOT/name).read_bytes()).hexdigest() for name in proof['source_sha256']}
assert source==proof['source_sha256']
m.q.atomic(HERE/'BEFORE_DEPLOY.json',dict(current=current,supervisor=sup,trainer=trainer_identity,runner=runner,frozen_source_sha256=source,step=json.loads((RUNTIME/'jobs/full_gpu1/STEP.json').read_text())))
for r in who:
 if m.q.alive({k:r[k] for k in ('pid','start_ticks')}):os.kill(r['pid'],signal.SIGTERM)
 deadline=time.monotonic()+15
 while m.q.alive({k:r[k] for k in ('pid','start_ticks')}) and time.monotonic()<deadline:time.sleep(.1)
 if m.q.alive({k:r[k] for k in ('pid','start_ticks')}):raise RuntimeError('Old controller did not exit')
assert identity(trainer['pid'])==trainer_identity and identity(runner['pid'])==runner
with (HERE/'supervisor_boot.log').open('x') as log:
 child=subprocess.Popen(['/usr/bin/python3','-u','-B',str(HERE/'queue_tuning.py'),'--supervise'],stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,start_new_session=True,cwd=ROOT)
receipt=dict(status='CONTINUATION_SUPERVISOR_STARTED',utc=m.q.utc(),new_supervisor=identity(child.pid),old_controllers_retired=who,trainer_unchanged=trainer_identity,runner_unchanged=runner,stage_order=['existing full9000','control4000(original9000 LR schedule)','AUX03 9000'],config_proof=str(HERE/'CONFIG_ACCEPTANCE.json'),frozen_sources_unchanged=len(source),runtime=str(RUNTIME))
m.q.atomic(HERE/'DEPLOYMENT.json',receipt);print(json.dumps(receipt))
