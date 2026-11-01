"""CRAFT 4000/9000 checkpoint outbox -> verified H20 dev jobs, existing SSH only."""
import argparse
import datetime
import fcntl
import hashlib
import json
import os
from pathlib import Path
import shlex
import shutil
import subprocess
import sys
import time
import traceback

HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[1]
CHUNK=256*1024**2
CLI=Path.home()/'.local/bin/fore-remote'
EXPECTED={'full_4000','full_9000','control_9000'}

def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        while b:=f.read(8*1024**2):h.update(b)
    return h.hexdigest()

def atomic(p,v):
    p.parent.mkdir(parents=True,exist_ok=True);q=p.with_name(p.name+'.'+str(os.getpid())+'.tmp')
    q.write_text(json.dumps(v,indent=2)+'\n');q.replace(p)

def utc():return datetime.datetime.now(datetime.timezone.utc).isoformat()

def safe_name(value):
    p=Path(value)
    if p.is_absolute() or '..' in p.parts or not p.parts:raise ValueError('Unsafe relative path')
    return p

def register(key,cp,receipt):
    directory=ROOT/'eval/craft_h20_20261101';path=directory/'REGISTRY.json'
    with (directory/'registration.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX);r=json.loads(path.read_text());templates=json.loads((directory/'TEMPLATES.json').read_text())
        if key in r['received']:return r
        groups=[]
        if not r['jobs']:groups.append(('fm42',None,None))
        groups.append((key,cp,receipt))
        for group,checkpoint,proof in groups:
            for kind,rep in [('e0',0),('e0',1),('e1',0)]:
                job=dict(templates[kind]);name=f'craftdev_20261101_{group}_{kind}_r{rep}'
                job.update(name=name,case=group,model_group=group,replicate=rep,out=str(ROOT/'eval/results'/name),
                    batch_id=r['batch_id'],panel='dev_odd' if kind=='e0' else 'screen2',
                    episodes=list(range(1,20,2)) if kind=='e0' else list(range(20,40)),
                    schedule_priority=[0 if kind=='e0' else 1,len(r['jobs']),rep],wait_original_drop15=False,
                    port_base=63300+10*len(r['jobs']))
                if checkpoint:
                    job.update(checkpoint=str(checkpoint),checkpoint_receipt=str(proof),service='craft',
                               checkpoint_layout='native',checkpoint_evidence=[])
                r['jobs'].append(job)
        r['received'].append(key);r['sealed']=set(r['received'])==EXPECTED
        atomic(path,r);return r

def receive(request):
    action=request['action']
    if action=='ping':return dict(ok=True,free=shutil.disk_usage(ROOT).free)
    key=request['key']
    if key not in EXPECTED:raise ValueError('Unregistered checkpoint')
    stage=HERE/'staging'/key;stage.mkdir(parents=True,exist_ok=True)
    manifest_path=stage/'SOURCE_MANIFEST.json'
    if action=='init':
        manifest=request['manifest']
        if manifest_path.exists() and json.loads(manifest_path.read_text())!=manifest:raise ValueError('Source manifest changed')
        if shutil.disk_usage(ROOT).free<150*1024**3+manifest['total_bytes']:raise RuntimeError('H20 space reserve below150GiB')
        atomic(manifest_path,manifest);return dict(ok=True,already_promoted=(stage/'VERIFIED.json').exists())
    manifest=json.loads(manifest_path.read_text())
    if action in ('status','put'):
        name=safe_name(request['path']);row=next(f for f in manifest['files'] if f['path']==str(name))
        chunk=row['chunks'][request['chunk']];p=stage/'checkpoint'/name;p.parent.mkdir(parents=True,exist_ok=True)
        if action=='status':
            good=False
            if p.exists():
                with p.open('rb') as f:f.seek(chunk['offset']);good=hashlib.sha256(f.read(chunk['size'])).hexdigest()==chunk['sha256']
            return dict(ok=True,verified=good)
        if shutil.disk_usage(ROOT).free<150*1024**3:raise RuntimeError('H20 space reserve below150GiB')
        data=sys.stdin.buffer.read(chunk['size']+1)
        if len(data)!=chunk['size'] or hashlib.sha256(data).hexdigest()!=chunk['sha256']:
            bad=stage/'quarantine'/str(time.time_ns());bad.parent.mkdir(exist_ok=True);bad.write_bytes(data)
            raise ValueError('Input chunk rejected; preserved quarantine bytes')
        with p.open('r+b' if p.exists() else 'wb') as f:
            f.seek(chunk['offset']);f.write(data);f.flush();os.fsync(f.fileno())
        return dict(ok=True,sha256=chunk['sha256'],bytes=len(data))
    if action=='promote':
        cp=ROOT/safe_name(manifest['destination'])
        source=cp if cp.exists() else stage/'checkpoint'
        rows=[]
        for row in manifest['files']:
            p=source/safe_name(row['path'])
            if p.stat().st_size!=row['size'] or sha(p)!=row['sha256']:raise ValueError('Final file verification failed: '+row['path'])
            rows.append(dict(path=row['path'],size=p.stat().st_size,mtime_ns=p.stat().st_mtime_ns,sha256=row['sha256']))
        if not cp.exists():cp.parent.mkdir(parents=True,exist_ok=True);source.rename(cp)
        proof=stage/'VERIFIED.json'
        atomic(proof,dict(status='PASS',verified=True,checkpoint_dir=str(cp),files=rows,utc=utc()))
        registered=register(key,cp,proof)
        return dict(ok=True,status='REGISTERED_DEV',checkpoint=str(cp),jobs=len(registered['jobs']),receipt=str(proof))
    raise ValueError('Unknown action')

def remote(request,data=None):
    command=shlex.join(['/home/yandong.wang/a100ns.sh','/usr/bin/python3','-B',str(HERE/'handoff.py'),
                        'receive','--request',json.dumps(request,separators=(',',':'))])
    p=subprocess.run([str(CLI),'h20-4','--purpose','weight_destination','--command',command],input=data or b'',
                     stdout=subprocess.PIPE,stderr=subprocess.PIPE,timeout=900)
    if p.returncode:raise RuntimeError('Existing channel failed: '+p.stderr.decode(errors='replace')[-1000:])
    result=json.loads(p.stdout)
    if not result.get('ok'):raise RuntimeError(str(result))
    return result

def source_manifest(key,cp):
    target=HERE/'manifests'/(key+'.json')
    if target.exists():return json.loads(target.read_text())
    if not (cp/'_CHECKPOINT_METADATA').exists():raise ValueError('No committed Orbax checkpoint')
    files=[]
    paths=[cp/'_CHECKPOINT_METADATA',*[p for scope in ('params','assets') for p in (cp/scope).rglob('*') if p.is_file()]]
    for p in sorted(paths):
        if p.is_symlink():raise ValueError('Symlinked checkpoint rejected')
        before=p.stat();chunks=[];whole=hashlib.sha256();offset=0
        with p.open('rb') as f:
            while block:=f.read(CHUNK):
                whole.update(block);chunks.append(dict(offset=offset,size=len(block),sha256=hashlib.sha256(block).hexdigest()));offset+=len(block)
        after=p.stat()
        if (before.st_size,before.st_mtime_ns)!=(after.st_size,after.st_mtime_ns):raise ValueError('Source checkpoint changed')
        files.append(dict(path=str(p.relative_to(cp)),size=before.st_size,sha256=whole.hexdigest(),chunks=chunks))
    manifest=dict(key=key,destination=str(cp.relative_to(ROOT)),source_checkpoint=str(cp),files=files,total_bytes=sum(x['size'] for x in files))
    atomic(target,manifest);return manifest

def transfer(key,event):
    cp=Path(event['checkpoint']);manifest=source_manifest(key,cp)
    initialized=remote(dict(action='init',key=key,manifest=manifest))
    if initialized.get('already_promoted'):return remote(dict(action='promote',key=key))
    for row in manifest['files']:
        with (cp/row['path']).open('rb') as f:
            for i,chunk in enumerate(row['chunks']):
                request=dict(key=key,path=row['path'],chunk=i)
                if remote(dict(request,action='status'))['verified']:continue
                f.seek(chunk['offset']);block=f.read(chunk['size'])
                if hashlib.sha256(block).hexdigest()!=chunk['sha256']:raise ValueError('Frozen source chunk changed')
                result=remote(dict(request,action='put'),block)
                if result['sha256']!=chunk['sha256']:raise ValueError('Chunk ACK differs')
                atomic(HERE/'STATE.json',dict(status='TRANSFERRING',key=key,path=row['path'],chunk=i,utc=utc()))
    return remote(dict(action='promote',key=key))

def watch():
    with (HERE/'watch.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        done={p.stem for p in (HERE/'completed').glob('*.json')} if (HERE/'completed').exists() else set()
        failed={p.stem for p in (HERE/'failed').glob('*.json')} if (HERE/'failed').exists() else set()
        retries={}
        deadline=time.monotonic()+72*3600
        while time.monotonic()<deadline and done|failed!=EXPECTED:
            for key in ['full_4000','full_9000','control_9000']:
                event=ROOT/'training/craft_20261031/runtime/eval_requests'/(key+'.json')
                if key in done|failed or not event.exists():continue
                try:
                    result=transfer(key,json.loads(event.read_text()))
                    atomic(HERE/'completed'/(key+'.json'),dict(result,utc=utc()));done.add(key)
                except Exception:
                    error=traceback.format_exc();atomic(HERE/'errors'/f'{key}_{time.time_ns()}.json',dict(error=error,utc=utc()))
                    atomic(HERE/'STATE.json',dict(status='RETRY_EXISTING_CHANNEL',key=key,error=error,utc=utc()))
                    retries[key]=retries.get(key,0)+1
                    if retries[key]>=4:
                        failed.add(key);atomic(HERE/'failed'/(key+'.json'),dict(status='FAILED_RETRIES_EXHAUSTED',error=error,utc=utc()))
                    time.sleep(30)
            atomic(HERE/'STATE.json',dict(status='COMPLETE_WITH_FAILURES' if done|failed==EXPECTED and failed else 'COMPLETE' if done==EXPECTED else 'WAIT_CHECKPOINT',completed=sorted(done),failed=sorted(failed),utc=utc()))
            time.sleep(20)

def supervise():
    with (HERE/'supervisor.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        for attempt in range(4):
            state=json.loads((HERE/'STATE.json').read_text()) if (HERE/'STATE.json').exists() else {}
            if state.get('status') in ('COMPLETE','COMPLETE_WITH_FAILURES'):return
            with (HERE/f'watch_{time.time_ns()}.log').open('x') as log:
                child=subprocess.Popen([sys.executable,'-u','-B',str(Path(__file__)),'watch'],stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT)
                born=time.time()
                while child.poll() is None:
                    state=json.loads((HERE/'STATE.json').read_text()) if (HERE/'STATE.json').exists() else {}
                    atomic(HERE/'SUPERVISOR.json',dict(status='RUNNING',pid=os.getpid(),child_pid=child.pid,attempt=attempt,utc=utc()))
                    stamp=datetime.datetime.fromisoformat(state['utc']).timestamp() if state.get('utc') else born
                    if time.time()-max(stamp,born)>1200:child.terminate();child.wait(timeout=30);break
                    time.sleep(20)
                if child.returncode==0:return
        atomic(HERE/'SUPERVISOR.json',dict(status='RESTART_LIMIT',utc=utc()))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('mode',choices=['watch','receive','supervise']);p.add_argument('--request');a=p.parse_args()
    if a.mode=='watch':watch()
    elif a.mode=='supervise':supervise()
    else:
        try:r=receive(json.loads(a.request))
        except Exception:r=dict(ok=False,error=traceback.format_exc())
        print(json.dumps(r),flush=True)
