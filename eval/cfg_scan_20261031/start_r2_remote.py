import os,subprocess,time
sys.path.insert(0,str(D));from controller_r2 import read,atomic,identity,same,now
W=D/'runtime';old=read(W/'PRE_R2_TAKEOVER.json');assert not same(old['keeper']) and not same(old['controller'])
assert pathlib.Path('/etc/vulkan/icd.d/nvidia_icd.json').is_file()
state=read(W/'state.json');repair=W/'R2_TECHNICAL_REARM.json'
if not repair.exists():
 atomic(repair,dict(utc=now(),reason='H20 Vulkan ICD override repaired in new launcher_r2; failed original attempts retained',previous_state=state))
 for name,rec in state['jobs'].items():
  state.setdefault('retry_limit_index',{})[name]=rec['attempt']+3
  if rec.get('status')=='FAILED':rec.update(status='RETRY_PENDING',rearmed_by=str(repair))
 atomic(W/'state.json',state)
with (W/'keeper_r2.log').open('x') as log:p=subprocess.Popen(['/usr/bin/python3','-B','-u',str(D/'controller_r2.py'),'--supervise'],cwd=D.parents[1],stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
time.sleep(1);assert p.poll() is None
r=dict(utc=now(),keeper=identity(p.pid,str(D/'controller_r2.py')),Vulkan_ICD='/etc/vulkan/icd.d/nvidia_icd.json',native_gpu_signalled=False)
atomic(W/'R2_STARTED.json',r);print(json.dumps(r),flush=True)
