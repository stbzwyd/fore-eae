"""Small host-local primitives for the authorized FORE GPU pool."""
import datetime
import json
import os
from pathlib import Path
import socket
import subprocess
import threading

HERE = Path(__file__).resolve().parent
E = HERE.parents[1]
HOSTS = {
    'a100-1': 'deepx-a100-40g-1', 'a100-2': 'deepx-a100-40g-2',
    'a100-3': 'deepx-a100-40g-3',
    'h20-1': 'dsw-256308-895bf55d5-cv7pl',
    'h20-2': 'dsw-256309-594799c9bb-hrf9t',
    'h20-3': 'dsw-256310-866b558db4-kvnfm',
    'h20-4': 'dsw-256313-7c5577578f-l44qk',
}


def utc():
    return datetime.datetime.now(datetime.timezone.utc).isoformat()


def host_key():
    return next(key for key, name in HOSTS.items() if name == socket.gethostname())


def root():
    if host_key().startswith('h20-'):
        return Path(os.environ.get('FORE_POOL_SHARED_ROOT', '/data/yandong.wang/workspace/fore/h20_shared_20261104'))/'validation/gpu_pool_20261104'
    return E/'validation/gpu_pool_20261104'


def runtime(key=None):
    return root()/'nodes'/(key or host_key())


def read(path):
    try:
        return json.loads(Path(path).read_text())
    except FileNotFoundError:
        return {}


def atomic(path, value):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name+f'.{os.getpid()}.{threading.get_ident()}.partial')
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2)+'\n')
    temporary.replace(path)


def identity(pid):
    fields = Path('/proc', str(pid), 'stat').read_text().rsplit(')', 1)[1].split()
    return dict(pid=pid, start_ticks=int(fields[19]))


def alive(who):
    try:
        return (who == identity(who['pid'])
                and Path('/proc', str(who['pid']), 'stat').read_text().rsplit(')', 1)[1].split()[0] != 'Z')
    except (OSError, KeyError):
        return False


def gpu_snapshot():
    command = ['nvidia-smi', '--query-gpu=index,uuid,name,memory.total,memory.used,utilization.gpu',
               '--format=csv,noheader,nounits']
    output = subprocess.check_output(command, text=True, timeout=20)
    apps = subprocess.check_output(['nvidia-smi', '--query-compute-apps=gpu_uuid,pid,used_gpu_memory',
                                   '--format=csv,noheader,nounits'], text=True, timeout=20)
    processes = []
    for row in apps.splitlines():
        values = [x.strip() for x in row.split(',')]
        if len(values) >= 3:
            processes.append(dict(uuid=values[0], pid=values[1], memory_mb=values[2]))
    cards = []
    for row in output.splitlines():
        index, uuid, name, total, used, util = [x.strip() for x in row.split(',')]
        attached = [x for x in processes if x['uuid'] == uuid]
        cards.append(dict(index=int(index), uuid=uuid, name=name, total_mb=int(total),
            used_mb=int(used), utilization=int(util), compute_processes=attached,
            idle=not attached and int(used) <= 256))
    return dict(utc=utc(), hostname=socket.gethostname(), host_key=host_key(), cards=cards,
                idle_gpu_indices=[x['index'] for x in cards if x['idle']],
                idle_rule='no NVML compute apps AND used memory <=256MiB; utilization alone is never sufficient')


def command_alive(directory):
    directory = Path(directory)
    if (directory/'EXIT.json').exists():
        return False
    start = read(directory/'STARTED.json')
    if alive(start.get('owner', {})):
        return True
    trainer = read(directory/'TRAINER_PID.json')
    try:
        argv = Path('/proc', str(trainer['pid']), 'cmdline').read_bytes().decode().split('\0')[:-1]
        state = Path('/proc', str(trainer['pid']), 'stat').read_text().rsplit(')', 1)[1].split()[0]
        return (state != 'Z' and argv == trainer['argv']
                and os.getpgid(trainer['pid']) == start['owner']['pid'])
    except (OSError, KeyError):
        return False
