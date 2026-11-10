"""Archive zero-scene B0 config failures and reload only the owned closure CPU queue."""
import datetime,fcntl,hashlib,importlib.util,json,os,signal,socket,subprocess,time
from pathlib import Path
E=Path(__file__).resolve().parents[3];W=E/'validation/closed_loop_20261110';O=W/'B0_BASE_REPAIR';H=E/'eval/closed_loop_20261110/controller.py'
assert socket.gethostname()=='deepx-a100-40g-2'
assert json.loads((O/'CPU_CHECK.json').read_text())['status']=='PASS'
s=importlib.util.spec_from_file_location('cpuowner',E/'validation/coverage_drain_20261109/reload_cpu_controllers.py');m=importlib.util.module_from_spec(s);s.loader.exec_module(m)
def read(p):return json.loads(p.read_text())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def write(p,d):p.parent.mkdir(parents=True,exist_ok=True);p.write_text(json.dumps(d,indent=2)+'\n')
gpu_before=m.gpu_pids();signalled=[]
for supervisor in (True,False):
 for folder in Path('/proc').iterdir():
  if not folder.name.isdigit():continue
  try:r=m.identity(int(folder.name))
  except (OSError,ValueError,IndexError):continue
  flag='--supervise' if supervisor else '--run'
  if r['uid']!=os.getuid() or str(H) not in r['argv'] or flag not in r['argv']:continue
  assert r['pid'] not in gpu_before
  if m.identity(r['pid'])['start_ticks']!=r['start_ticks']:raise RuntimeError('CPU process changed')
  os.kill(r['pid'],signal.SIGTERM);signalled.append(r)
time.sleep(2);N=W/'nodes/a100-2';locks=[]
for name in ('queue.lock','supervisor.lock'):
 f=(N/name).open('a');fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB);locks.append(f)
jobs=[j for j in read(W/'MANIFEST.json')['jobs'] if j['model']=='B0'];assert len(jobs)==2;applied=[]
for j in jobs:
 d=W/'jobs'/j['name'];lock=(d/'job.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB);locks.append(lock)
 marker=d/'B0_BASE_TECHNICAL_RETRY.json'
 if marker.exists():applied.append(read(marker));continue
 terminal=d/'TERMINAL.json';t=read(terminal);assert t['status']=='FAILED' and t['attempt']==0 and (d/'attempt0/EXIT.json').exists() and not (d/'attempt1').exists()
 out=Path(j['summary']).parent;summary=read(out/'summary.json');assert summary['episodes']==0 and not summary['complete'];assert not list(out.glob('*/episode*/result.json'))
 archive=d/'attempt0/failed_output';archive.mkdir();mapping=[]
 for source in sorted(out.rglob('*')):
  if source.is_file():mapping.append(dict(source=str(source),archive=str(archive/source.relative_to(out)),sha256=sha(source),bytes=source.stat().st_size))
 for entry in list(out.iterdir()):entry.rename(archive/entry.name)
 archived_terminal=d/'attempt0/TERMINAL_FAILED_CHECK.json';terminal_digest=sha(terminal);terminal.rename(archived_terminal)
 value=dict(job=j['name'],checkpoint=j['checkpoint'],old_variant='check',new_variant='base',retry_attempt=1,max_additional_attempts=1,
  reason='B0 server config expected ck_query/ck_out absent from checkpoint; zero scenes executed',
  old_terminal=str(terminal),archived_terminal=str(archived_terminal),terminal_sha256=terminal_digest,
  frozen_descriptor=j['descriptor'],frozen_descriptor_sha256=sha(Path(j['descriptor'])),archive=mapping,
  utc=datetime.datetime.now(datetime.timezone.utc).isoformat())
 write(marker,value);applied.append(value)
for f in locks:f.close()
stamp=datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%dT%H%M%SZ')
with (N/('b0_base_reload_'+stamp+'.log')).open('x') as log:child=subprocess.Popen(['/usr/bin/python3','-B','-u',str(H),'--supervise'],cwd=E,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
receipt=dict(status='B0_BASE_ONE_RETRY_ARMED',utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),jobs=applied,
 cpu_signalled=signalled,new_cpu_supervisor_pid=child.pid,gpu_pids_before=gpu_before,gpu_pids_after=m.gpu_pids(),gpu_pids_signalled=[],frozen_descriptors_unchanged=True)
write(O/'APPLIED.json',receipt);print(json.dumps(dict(status=receipt['status'],jobs=[j['job'] for j in applied],cpu_supervisor=child.pid,gpu_pids_signalled=[])))
