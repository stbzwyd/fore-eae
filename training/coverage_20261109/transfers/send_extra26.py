"""Finite lossless chunk transfer over the existing authenticated framed channel.

No login/token, no changes to channel pools, no source deletion. Each256MiB raw
chunk is compressed, checked after decompression and checked after disk write.
The final destination file is published only after its full SHA also matches.
"""
from pathlib import Path
import argparse, collections, concurrent.futures, datetime, fcntl, hashlib, json, os, shlex, subprocess, threading, time, zlib

H=Path(__file__).resolve().parent;E=H.parents[2]
SOURCE=E/'training/cf_demos/extra26_s4500000_20261106_v1'
CLI='/home/yandong.wang/.local/bin/fore-remote'
CHUNK=256*1024**2
FILES=('images.npy','state.npy','segments.json','summary.json','DATA_READY.json')
REMOTE_RECEIVER=H/'receiver.py'


def now():return datetime.datetime.now(datetime.timezone.utc).isoformat()


def put(path,value):
    path.parent.mkdir(parents=True,exist_ok=True);temp=path.with_name(path.name+'.tmp.'+str(os.getpid()));temp.write_text(json.dumps(value,indent=2)+'\n');temp.replace(path)


def call(host,op,metadata,data=None,timeout=1200):
    command=shlex.join(['/usr/bin/python3','-B',str(REMOTE_RECEIVER),op,'--metadata',json.dumps(metadata,separators=(',',':'))])
    purpose='weight_destination' if op=='receive' else 'status'
    r=subprocess.run([CLI,host,'--purpose',purpose,'--command',command],input=data,capture_output=True,timeout=timeout)
    if r.returncode:raise RuntimeError('Existing channel/receiver failed rc='+str(r.returncode)+': '+r.stderr[-1500:].decode(errors='replace'))
    value=json.loads(r.stdout)
    if not value.get('ok'):raise ValueError('Receiver missing success receipt')
    return value


def compress(raw,meta):
    compressed=zlib.compress(raw,1)
    return dict(meta,sha256=hashlib.sha256(raw).hexdigest(),compressed_size=len(compressed),
                compressed_sha256=hashlib.sha256(compressed).hexdigest()),compressed


def deploy(host):
    payload=(H/'receiver.py').read_bytes();digest=hashlib.sha256(payload).hexdigest()
    code='import sys,pathlib,hashlib,json,os;p=pathlib.Path('+repr(str(REMOTE_RECEIVER))+');data=sys.stdin.buffer.read();assert hashlib.sha256(data).hexdigest()=='+repr(digest)+';os.umask(0);p.parent.mkdir(parents=True,exist_ok=True);q=p.with_name(p.name+".deploy");q.write_bytes(data);q.replace(p);print(json.dumps(dict(ok=True)))'
    r=subprocess.run([CLI,host,'--purpose','deploy','--command',shlex.join(['python3','-c',code])],input=payload,capture_output=True,timeout=60)
    if r.returncode:raise RuntimeError(r.stderr[-1500:].decode(errors='replace'))
    assert json.loads(r.stdout)['ok']


def run(host):
    state=dict(status='STARTING',utc=now(),pid=os.getpid(),source=str(SOURCE),host=host,
               total_bytes=sum((SOURCE/n).stat().st_size for n in FILES),verified_bytes=0,compressed_bytes_sent=0)
    mutex=threading.Lock();finished=threading.Event()
    def update(**values):
        with mutex:state.update(values,utc=now());put(H/'CURRENT.json',dict(state))
    def heartbeat():
        while not finished.wait(10):update()
    with (H/'sender.lock').open('a') as guard:
        fcntl.flock(guard,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if (H.parent/'DATA_TRANSFER_READY.json').exists():return
        threading.Thread(target=heartbeat,daemon=True).start()
        try:
            deploy(host)
            inventory=call(host,'inventory',dict(files=list(FILES)),timeout=60)['inventory']
            manifest=dict(source=str(SOURCE),chunk_bytes=CHUNK,files={},created_utc=now())
            with concurrent.futures.ThreadPoolExecutor(max_workers=2) as executor:
                for name in FILES:
                    path=SOURCE/name;before=path.stat();fullhash=hashlib.sha256();pending=collections.deque();file_chunks=[]
                    with path.open('rb') as source:
                        offset=0;eof=False
                        while pending or not eof:
                            while len(pending)<2 and not eof:
                                raw=source.read(CHUNK)
                                if not raw:eof=True;break
                                fullhash.update(raw)
                                meta=dict(name=name,offset=offset,size=len(raw),file_size=before.st_size)
                                pending.append(executor.submit(compress,raw,meta));offset+=len(raw)
                            if not pending:continue
                            chunk,packed=pending.popleft().result();file_chunks.append(chunk)
                            previous=inventory[name]['chunks'].get(str(chunk['offset']))
                            if previous and all(previous.get(k)==chunk[k] for k in ['size','sha256','file_size']):
                                update(status='RESUME_VERIFIED_CHUNK',file=name,offset=chunk['offset'],verified_bytes=state['verified_bytes']+chunk['size']);continue
                            for attempt in range(3):
                                update(status='TRANSFERRING',file=name,offset=chunk['offset'],attempt=attempt,
                                       chunk_raw_bytes=chunk['size'],chunk_compressed_bytes=len(packed))
                                try:
                                    result=call(host,'receive',chunk,packed)
                                    assert result['sha256']==chunk['sha256'] and result['size']==chunk['size']
                                    break
                                except Exception as ex:
                                    put(H/'errors'/(str(time.time_ns())+'.json'),dict(error=repr(ex),file=name,offset=chunk['offset'],attempt=attempt,utc=now()))
                                    if attempt==2:raise
                                    time.sleep(15)
                            update(verified_bytes=state['verified_bytes']+chunk['size'],compressed_bytes_sent=state['compressed_bytes_sent']+len(packed))
                            with (H/'CHUNKS.jsonl').open('a') as log:log.write(json.dumps(dict(chunk,verified_utc=now()))+'\n')
                            del packed
                    after=path.stat()
                    if (before.st_size,before.st_mtime_ns,before.st_ino)!=(after.st_size,after.st_mtime_ns,after.st_ino):raise RuntimeError('Frozen source changed')
                    record=dict(name=name,size=before.st_size,sha256=fullhash.hexdigest(),chunks=file_chunks)
                    manifest['files'][name]=record;put(H/'SOURCE_MANIFEST.json',manifest)
                    update(status='VERIFYING_FULL_DESTINATION_SHA',file=name)
                    call(host,'finalize',{k:record[k] for k in ('name','size','sha256')},timeout=3600)
            compact=dict(manifest,files={name:{k:record[k] for k in ('name','size','sha256')}
                                        for name,record in manifest['files'].items()})
            receipt=call(host,'ready',compact,timeout=120)['receipt']
            put(H.parent/'DATA_TRANSFER_READY.json',receipt)
            update(status='READY',receipt=str(H.parent/'DATA_TRANSFER_READY.json'))
        except Exception as ex:
            update(status='FAILED_BOUNDED',error=repr(ex),new_login_attempted=False)
            raise
        finally:finished.set()


def main():
    p=argparse.ArgumentParser();p.add_argument('--host',default='h20-3');p.add_argument('--start',action='store_true');a=p.parse_args()
    H.mkdir(parents=True,exist_ok=True)
    if a.start:
        with (H/'launch.lock').open('a') as lock:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            old=json.loads((H/'STARTED.json').read_text()) if (H/'STARTED.json').exists() else {}
            if old:
                try:
                    cmd=Path('/proc',str(old['pid']),'cmdline').read_bytes().decode().split('\0')
                    if str(Path(__file__)) in cmd:print(json.dumps(dict(status='EXISTING',**old)));return
                except OSError:pass
            log=(H/'sender.log').open('a')
            child=subprocess.Popen(['/usr/bin/python3','-B','-u',str(Path(__file__)),'--host',a.host],stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
            value=dict(pid=child.pid,utc=now(),source=str(SOURCE),host=a.host)
            put(H/'STARTED.json',value);print(json.dumps(value));return
    run(a.host)


if __name__=='__main__':main()
