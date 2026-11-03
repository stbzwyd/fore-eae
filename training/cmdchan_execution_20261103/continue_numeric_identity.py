"""A100 operator entry: inspect once after SSH recovery, then idempotently apply continuation.

No login, automatic reconnect, retry loop or GPU diagnosis. --inspect is read-only.
"""
import argparse
import ast
import base64
import datetime
import hashlib
import json
from pathlib import Path
import shlex
import subprocess

HERE=Path(__file__).resolve().parent
REMOTE=r'''
import argparse,base64,datetime,fcntl,hashlib,json,os,shutil,subprocess,time
from pathlib import Path
root=Path('/data/yandong_claude_xfer/fore_eae')
dest=root/'training/cmdchan_execution_20261103';run=root/'validation/cmdchan_execution_20261103'
def read(p):return json.loads(p.read_text()) if p.exists() else None
def ident(pid):
 try:
  parts=Path(f'/proc/{pid}/stat').read_text().split(') ',1)[1].split()
  return dict(pid=pid,start_ticks=int(parts[19]),state=parts[0])
 except FileNotFoundError:return None
def live(owner):
 actual=ident(owner['pid']) if owner else None
 return bool(actual and actual['start_ticks']==owner['start_ticks'] and actual['state']!='Z')
def snapshot():
 state=read(run/'STATE.json') or {};supervisor=read(run/'SUPERVISOR.json') or {}
 active=[]
 for p in Path('/proc').iterdir():
  if not p.name.isdigit():continue
  try:
   argv=p.joinpath('cmdline').read_bytes().decode().split('\0')[:-1]
   if '-c' in argv:continue
   if any('/cmdchan_20261103/' in a or '/cmdchan_execution_20261103/entry.py' in a or '/cmdchan_shared_launch.py' in a for a in argv):
    who=ident(int(p.name))
    if who and who['state']!='Z':active.append(dict(who,argv=argv))
  except (FileNotFoundError,PermissionError,ProcessLookupError):pass
 return dict(state=state,supervisor=supervisor,queue_alive=live(state.get('owner')),
  supervisor_alive=live(supervisor.get('owner')),decision=read(run/'NUMERIC_IDENTITY_DECISION.json'),
  active_cmdchan_processes=active,
  queue_sha256=hashlib.sha256((dest/'queue.py').read_bytes()).hexdigest(),
  entry_sha256=hashlib.sha256((dest/'entry.py').read_bytes()).hexdigest())
payload=PAYLOAD
if not payload['apply']:
 print(json.dumps(snapshot(),ensure_ascii=False));raise SystemExit(0)
lock=(run/'NUMERIC_CONTINUATION_DEPLOY.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
before=snapshot();state=before['state'];decision=before['decision']
if before['queue_alive']:
 print(json.dumps(dict(status='ALREADY_RUNNING_NO_CHANGE',snapshot=before),ensure_ascii=False));raise SystemExit(0)
if before['supervisor_alive']:
 print(json.dumps(dict(status='LIVE_SUPERVISOR_NO_CHANGE',snapshot=before),ensure_ascii=False));raise SystemExit(0)
if before['active_cmdchan_processes']:
 print(json.dumps(dict(status='EXISTING_CMDCHAN_PROCESS_NO_CHANGE',snapshot=before),ensure_ascii=False));raise SystemExit(0)
if state.get('status')=='COMPLETE':
 print(json.dumps(dict(status='ALREADY_COMPLETE',snapshot=before),ensure_ascii=False));raise SystemExit(0)
if state.get('status')!='FAILED' or 'Real FM42 zero-init identity failed' not in state.get('error',''):
 raise RuntimeError('Not the original identity failure; inspect this new condition instead of restarting')
source=Path('/data/yandong.wang/workspace/fore/v2/runs/20261020_eae/training/cmdchan_20261103')
# This command runs outside a100ns; use the physical local source mirror for SHA only.
physical=Path('/home/yandong.wang/a100root')/source.relative_to('/')
actual={n:hashlib.sha256((physical/n).read_bytes()).hexdigest() for n in payload['expected']}
if actual!=payload['expected']:raise RuntimeError('Core source changed; continuation applies only to recorded files')
paths=[run/'jobs/identity_same_config/attempt_20261103T090950Z/RESULT.json',
 run/'jobs/identity_euler_probe/attempt_20261103T091618Z/RESULT.json',
 run/'jobs/identity_consumer_probe/attempt_20261103T092236Z/RESULT.json']
consumer=read(paths[-1])
assert consumer['single_step']['delta_max_abs']==0.0
assert consumer['single_step']['hidden']['equal']
assert consumer['zero_stub_diagnostic_only']['action']['equal']
assert consumer['zero_stub_diagnostic_only']['check']['equal']
stamp=datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%dT%H%M%SZ')
archive=run/'archive'/('numeric_identity_'+stamp);archive.mkdir(parents=True,exist_ok=False)
for n in ['STATE.json','SUPERVISOR.json']:
 if (run/n).exists():shutil.copy2(run/n,archive/n)
q=dest/'queue.py';shutil.copy2(q,archive/'queue_before_numeric_decision.py')
data=base64.b64decode(payload['queue_base64']);tmp=q.with_suffix('.pending.py');tmp.write_bytes(data);tmp.replace(q)
if decision is None:
 decision=dict(status='WARN_PROCEED_SMOKE',utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
  basis='User standing instruction: 工程门槛不过时，标记后继续往下跑。拒绝审计过重。Root explicitly applies it only to this verified numerical discrepancy.',
  original_identity_passed=False,threshold_changed=False,
  original_identity_sha256=hashlib.sha256((run/'IDENTITY_GPU.json').read_bytes()).hexdigest(),
  source_sha256=actual,diagnostics=[dict(path=str(p),sha256=hashlib.sha256(p.read_bytes()).hexdigest()) for p in paths],
  findings=dict(reference_test_ck_queries_was_wrong=True,same_config_hidden_equal=True,zero_delta=True,
    base_velocity_max_diff=consumer['single_step']['base_velocity']['max_abs_diff'],
    full_action_max_diff=consumer['real_channel']['action']['max_abs_diff'],zero_stub_recovers_exact_identity=True),
  scope='Continue approved real 20-step smoke and subsequent arms. Preserve exact-identity FAIL; all other checks unchanged. No core changes or multi-forward repair.',archive=str(archive))
 with (run/'NUMERIC_IDENTITY_DECISION.json').open('x') as f:json.dump(decision,f,ensure_ascii=False,indent=2)
else:
 if decision.get('status')!='WARN_PROCEED_SMOKE' or decision.get('source_sha256')!=actual:
  raise RuntimeError('Existing continuation decision differs; no overwrite')
logpath=run/('queue_numeric_continue_'+stamp+'.log')
with logpath.open('ab',buffering=0) as log:
 queue=subprocess.Popen(['/home/yandong.wang/a100ns.sh','/usr/bin/python3','-u','-B',str(q),'--run'],
  stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
for _ in range(30):
 time.sleep(.3);current=read(run/'STATE.json') or {}
 if current.get('owner',{}).get('pid')==queue.pid and current.get('status')!='FAILED':break
if queue.poll() is not None:raise RuntimeError('Queue continuation exited: '+logpath.read_text()[-2000:])
with (run/('supervisor_numeric_continue_'+stamp+'.log')).open('ab',buffering=0) as log:
 supervisor=subprocess.Popen(['/home/yandong.wang/a100ns.sh','/usr/bin/python3','-u','-B',str(dest/'supervise.py')],
  stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
print(json.dumps(dict(status='CONTINUED_NUMERIC_WARN',queue_pid=queue.pid,supervisor_pid=supervisor.pid,
 archive=str(archive),log=str(logpath),decision=decision,queue_sha256=hashlib.sha256(q.read_bytes()).hexdigest(),snapshot=snapshot()),ensure_ascii=False))
'''


def main():
    p=argparse.ArgumentParser();g=p.add_mutually_exclusive_group(required=True)
    g.add_argument('--inspect',action='store_true');g.add_argument('--apply',action='store_true');a=p.parse_args()
    source=(HERE/'queue.py').read_text()
    expected=next(ast.literal_eval(n.value) for n in ast.parse(source).body if isinstance(n,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='EXPECTED' for t in n.targets))
    payload=dict(apply=a.apply,expected=expected,queue_base64=base64.b64encode(source.encode()).decode())
    command=REMOTE.replace('PAYLOAD',repr(payload))
    args=['/home/yandong.wang/.local/bin/fore-remote','h20-4','--purpose','deploy' if a.apply else 'status',
          '--command',shlex.join(['/usr/bin/python3','-c',command])]
    try:
        result=subprocess.run(args,capture_output=True,text=True,timeout=40)
        receipt=dict(utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),mode='apply' if a.apply else 'inspect',
                     returncode=result.returncode,stdout=result.stdout,stderr=result.stderr)
    except subprocess.TimeoutExpired:
        receipt=dict(utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),mode='apply' if a.apply else 'inspect',
                     returncode=124,error='Transport request timed out; remote execution status unknown. Inspect once after recovery; do not blindly reapply.')
    path=HERE/('CONTINUATION_'+receipt['mode'].upper()+'_'+datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%dT%H%M%SZ')+'.json')
    path.write_text(json.dumps(receipt,ensure_ascii=False,indent=2)+'\n')
    print(json.dumps(receipt,ensure_ascii=False));raise SystemExit(receipt['returncode'])


if __name__=='__main__':main()
