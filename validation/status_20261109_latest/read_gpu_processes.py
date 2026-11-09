"""One read-only GPU/process snapshot; no process or scheduling mutations."""
import csv
import datetime as dt
import json
from pathlib import Path
import pwd
import re
import socket
import subprocess


def call(args):
    return subprocess.check_output(args,text=True,timeout=20)


def clean(text):
    text=re.sub(r'hf_[A-Za-z0-9]+','[REDACTED]',text)
    return re.sub(r'(?i)(--?(?:token|password|api[_-]?key|secret)(?:=|\s+))[^\s]+',r'\1[REDACTED]',text)


def process(pid):
    root=Path('/proc')/str(pid)
    try:
        uid=root.stat().st_uid
        argv=root.joinpath('cmdline').read_bytes().decode(errors='replace').replace('\0',' ').strip()
        try: cwd=str(root.joinpath('cwd').resolve(strict=True))
        except OSError: cwd=None
        return dict(pid=int(pid),uid=uid,user=pwd.getpwuid(uid).pw_name,argv=clean(argv),cwd=cwd)
    except (OSError,KeyError) as e:
        return dict(pid=int(pid),owner_unknown=str(e))


cards=[]
raw=call(['nvidia-smi','--query-gpu=index,uuid,name,memory.total,memory.used,utilization.gpu','--format=csv,noheader,nounits'])
for row in csv.reader(raw.splitlines(),skipinitialspace=True):
    cards.append(dict(index=int(row[0]),uuid=row[1],name=row[2],total_mb=int(row[3]),used_mb=int(row[4]),utilization=int(row[5]),processes=[]))
raw=call(['nvidia-smi','--query-compute-apps=pid,gpu_uuid,used_memory','--format=csv,noheader,nounits'])
processes={}
for row in csv.reader(raw.splitlines(),skipinitialspace=True):
    if len(row)<3:continue
    pid=int(row[0]);processes.setdefault(pid,process(pid))
    for card in cards:
        if card['uuid']==row[1]:card['processes'].append(dict(processes[pid],memory_mb=row[2]))
for card in cards:card['idle']=not card['processes'] and card['used_mb']<=256
print(json.dumps(dict(utc=dt.datetime.now(dt.timezone.utc).isoformat(),hostname=socket.gethostname(),cards=cards,idle_gpu_indices=[c['index'] for c in cards if c['idle']]),ensure_ascii=False))
