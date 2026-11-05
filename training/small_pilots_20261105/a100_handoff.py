"""Finite A100 P terminal receipt and 256-MiB SHA transfer; existing SSH only."""
import argparse, datetime, fcntl, importlib.util, json, os
from pathlib import Path
import shlex, socket, subprocess, sys, time, traceback
import external_assignment as external
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[1]
WORK=HERE/'runtime_a100';HANDOFF=HERE/'a100_handoff_runtime'
SHARED=Path('/data/yandong.wang/workspace/fore/h20_shared_20261104')
REMOTE_WORK=SHARED/'training/small_pilots_20261105/runtime_h20'
REMOTE_HANDOFF=REMOTE_WORK/'a100_handoff'
REMOTE_ENTRY=ROOT/'training/small_pilots_20261105/a100_handoff.py'
CLI=Path('/home/yandong.wang/.local/bin/fore-remote');NAME='sep2x2_20261105_plain_s42'
SOURCE=ROOT/'checkpoints/pi05_aloha_full_base'/NAME/'4000'
spec=importlib.util.spec_from_file_location('pilot_a100_sha_transport',ROOT/'transfers/craft_20261101/handoff.py')
transport=importlib.util.module_from_spec(spec);spec.loader.exec_module(transport)
read=external.read;atomic=external.atomic

def utc():return datetime.datetime.now(datetime.timezone.utc).isoformat()
def validate(value):
    status=value.get('status')
    if status not in ('COMPLETE','FAILED') or value.get('source_terminal',{}).get('status')!=status:raise ValueError('Require real matching training terminal')
    if value.get('arm')!='p' or value.get('source_host')!='a100-3' or Path(value.get('source_checkpoint',''))!=SOURCE:raise ValueError('Wrong P source identity')
    return value

def publish_result(value):
    validate(value)
    if external.assignment(REMOTE_WORK,'p').get('assigned_host')!='a100-3':raise ValueError('P is not assigned to A100-3')
    target=REMOTE_WORK/'external_results/p.json';old=read(target)
    if old.get('checkpoint_ready') and old.get('status')==value['status']:value=old
    else:atomic(target,value)
    external.sync_results(REMOTE_WORK,{'p':NAME})
    return dict(ok=True,status='REAL_TERMINAL_PUBLISHED',checkpoint_ready=value.get('checkpoint_ready',False))

def promoted(key,cp,receipt):
    if key!='p':raise ValueError('Only P is assigned here')
    value=validate(read(REMOTE_WORK/'external_results/p.json'))
    if value['status']!='COMPLETE':raise ValueError('Cannot promote failed training')
    value.update(checkpoint_ready=True,checkpoint=str(cp),transfer_receipt=str(receipt),checkpoint_verified_utc=utc())
    publish_result(value)
    return {'jobs':[]}  # h20_eval.py alone registers the existing three jobs.

def configure(receiver=False):
    transport.ROOT=SHARED if receiver else ROOT
    transport.HERE=REMOTE_HANDOFF if receiver else HANDOFF
    transport.EXPECTED={'p'};transport.remote=remote;transport.register=promoted

def receive(request):
    if not socket.gethostname().startswith('dsw-256313-'):raise RuntimeError('H20-4 receiver only')
    if request.get('action')=='external_result':return publish_result(request['value'])
    configure(True);value=transport.receive(request)
    if request.get('action')=='promote':value['status']='VERIFIED_EXTERNAL_CHECKPOINT'
    return value

def remote(request,data=None):
    command=shlex.join(['/usr/bin/python3','-B',str(REMOTE_ENTRY),'--receive','--request',json.dumps(request,separators=(',',':'))])
    proc=subprocess.run([str(CLI),'h20-4','--purpose','weight_destination','--command',command],input=data or b'',capture_output=True,timeout=900)
    if proc.returncode:raise RuntimeError('Existing SSH failed: '+proc.stderr.decode(errors='replace')[-1500:])
    value=json.loads(proc.stdout)
    if not value.get('ok'):raise RuntimeError(str(value))
    return value

def state(status,**kw):atomic(HANDOFF/'STATE.json',dict(status=status,utc=utc(),arm='p',gpu_started=False,**kw))
def watch():
    if not socket.gethostname().startswith('deepx-a100-'):raise RuntimeError('A100 source watcher only')
    directory=WORK/'arms/p';directory.mkdir(parents=True,exist_ok=True)
    with (directory/'handoff.lock').open('a') as guard:
        try:fcntl.flock(guard,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:return 0
        configure();failures=0;deadline=time.monotonic()+96*3600
        while time.monotonic()<deadline:
            if (HANDOFF/'COMPLETE.json').exists() or (HANDOFF/'NEEDS_ATTENTION.json').exists():return 0
            value=read(directory/'OUTBOUND_EXTERNAL_RESULT.json')
            if not value:state('WAIT_REAL_TRAINING_TERMINAL');time.sleep(30);continue
            try:
                validate(value)
                if not (HANDOFF/'METADATA_PUBLISHED.json').exists():
                    result=remote(dict(action='external_result',value=value))
                    atomic(HANDOFF/'METADATA_PUBLISHED.json',dict(result,utc=utc(),source_terminal=value))
                if value['status']=='FAILED':
                    atomic(HANDOFF/'COMPLETE.json',dict(status='FAILED_TRAINING_REPORTED',utc=utc(),source=value));state('FAILED_TRAINING_REPORTED');return 0
                if not all((SOURCE/p).exists() for p in ('_CHECKPOINT_METADATA','params/_METADATA')):
                    state('WAIT_NATIVE_CHECKPOINT',metadata_already_published=True,checkpoint=str(SOURCE));time.sleep(30);continue
                state('HASHING_OR_RESUMING_CHECKPOINT',checkpoint=str(SOURCE))
                result=transport.transfer('p',dict(checkpoint=str(SOURCE)))
                proof=dict(status='VERIFIED_CHECKPOINT_MIRRORED',utc=utc(),result=result)
                atomic(HANDOFF/'COMPLETE.json',proof);atomic(directory/'HANDOFF_COMPLETE.json',proof)
                state('COMPLETE',checkpoint=result['checkpoint'],transfer_receipt=result.get('receipt'));return 0
            except Exception:
                failures+=1;error=traceback.format_exc()
                atomic(HANDOFF/'errors'/f'{time.time_ns()}.json',dict(attempt=failures,utc=utc(),error=error))
                state('RETRY_EXISTING_CHANNEL',attempt=failures,error=error)
                if failures>=4:
                    atomic(HANDOFF/'NEEDS_ATTENTION.json',dict(status='FINITE_RETRY_LIMIT',utc=utc(),training_terminal_preserved=True,chunks_preserved=True));return 5
                time.sleep(30)
        atomic(HANDOFF/'DEADLINE.json',dict(status='FINITE_96H_LIMIT',utc=utc(),chunks_preserved=True));return 5

def identity(pid):
    try:
        v=Path('/proc',str(pid),'stat').read_text().rsplit(')',1)[1].split()
        return dict(pid=pid,start_ticks=int(v[19])) if v[0]!='Z' else None
    except OSError:return None

def supervise():
    HANDOFF.mkdir(parents=True,exist_ok=True)
    with (HANDOFF/'supervisor.lock').open('a') as guard:
        try:fcntl.flock(guard,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:return 0
        for attempt in range(4):
            if (HANDOFF/'COMPLETE.json').exists() or (HANDOFF/'NEEDS_ATTENTION.json').exists():return 0
            with (HANDOFF/f'watch_{time.time_ns()}.log').open('x') as log:
                child=subprocess.Popen([sys.executable,'-u','-B',str(Path(__file__)),'--arm','p'],stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
            born=time.time()
            while child.poll() is None:
                atomic(HANDOFF/'SUPERVISOR.json',dict(status='RUNNING',utc=utc(),owner=identity(os.getpid()),child=identity(child.pid),attempt=attempt))
                stamp=read(HANDOFF/'STATE.json').get('utc');updated=datetime.datetime.fromisoformat(stamp).timestamp() if stamp else born
                if time.time()-max(updated,born)>1200:child.terminate();child.wait(timeout=30);break
                time.sleep(20)
            if child.returncode==0:return 0
        atomic(HANDOFF/'NEEDS_ATTENTION.json',dict(status='FINITE_CPU_RESTART_LIMIT',utc=utc()));return 5

def main():
    p=argparse.ArgumentParser();p.add_argument('--arm',choices=['p'],default='p');p.add_argument('--supervise',action='store_true');p.add_argument('--receive',action='store_true');p.add_argument('--request');a=p.parse_args()
    if a.receive:
        try:value=receive(json.loads(a.request))
        except Exception:value=dict(ok=False,error=traceback.format_exc())
        print(json.dumps(value),flush=True);return 0
    return supervise() if a.supervise else watch()
if __name__=='__main__':raise SystemExit(main())
