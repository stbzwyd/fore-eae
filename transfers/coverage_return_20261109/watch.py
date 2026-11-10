"""Return the ten approved H20 checkpoints over the existing authenticated relay.

One workstation copy at a time; no SSH login/authentication commands. A model
becomes eligible for A100 evaluation only after the SHA-verifying relay has
finished and the staged physical directory is promoted without overwriting.
"""
import argparse
import datetime as dt
import fcntl
import hashlib
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys
import time

HERE = Path(__file__).resolve().parent
E = HERE.parents[1]
TRAIN = E / 'training/coverage_20261109'
SHARED = Path('/data/yandong.wang/workspace/fore/h20_shared_20261104')
REMOTE = '/home/yandong.wang/.local/bin/fore-remote'
HOSTS = {'dsw-256308-895bf55d5-cv7pl': 'h20-1', 'dsw-256309-594799c9bb-hrf9t': 'h20-2',
         'dsw-256310-866b558db4-kvnfm': 'h20-3', 'dsw-256313-7c5577578f-l44qk': 'h20-4'}


def now():
    return dt.datetime.now(dt.timezone.utc).isoformat()


def read(path):
    try:
        return json.loads(Path(path).read_text())
    except FileNotFoundError:
        return {}


def put(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + '.' + str(os.getpid()) + '.partial')
    temp.write_text(json.dumps(value, indent=2) + '\n')
    temp.replace(path)


def remote(host, program, purpose='status', timeout=45):
    result = subprocess.run([REMOTE, host, '--purpose', purpose, '--command',
        shlex.join(['/usr/bin/python3', '-c', program])], capture_output=True, text=True, timeout=timeout)
    if result.returncode:
        raise RuntimeError(result.stderr[-1200:] or result.stdout[-1200:])
    return json.loads(result.stdout)


def expected_checkpoint(name):
    return SHARED / 'checkpoints/pi05_aloha_full_base' / name / '9000'


def validate_event(event, job):
    if event.get('status') != 'EVAL_READY' or event.get('name') != job['name']:
        raise ValueError('Unexpected ready event')
    for key, expected in [('group', job['group']), ('model', job['model']),
                          ('query_count', job['query_count']), ('training_seed', job['seed']),
                          ('stage_steps', 9000), ('total_steps', 10000), ('panels', job['eval_panels'])]:
        if event.get(key) != expected:
            raise ValueError('Ready event recipe differs: ' + key)
    if event.get('checkpoint') != str(expected_checkpoint(job['name'])):
        raise ValueError('Checkpoint outside the approved final destination')
    if job['group'] in ('C', 'D', 'IOQ') and (not event.get('held8_locked') or any('held8' in p for p in event['panels'])):
        raise ValueError('Development-only held8 lock changed')
    if job['group'] == 'R1' and (job.get('cf_fraction') != 0 or event.get('cf_fraction') != 0):
        raise ValueError('No-CF control must explicitly record zero CF fraction')
    if event.get('source_host') not in HOSTS:
        raise ValueError('Unknown H20 source')


def list_events(host):
    program = ('from pathlib import Path;import json;root=Path(' + repr(str(TRAIN / 'runtime/eval_requests'))
        + ');print(json.dumps({p.stem:json.loads(p.read_text()) for p in root.glob("*.json")}))')
    return remote(host, program)


def workstation_program(job, event):
    """Self-contained durable copier: reuses fore-run/relay_copy, never ssh login."""
    name = job['name']
    # relay_copy predates fore-remote: its keys are h20 (= H20-4),
    # h20-3 and a100. All H20 nodes share this canonical checkpoint path.
    # Use an accepted source alias; keep the event's actual training host.
    relay_host = 'h20-3' if HOSTS[event['source_host']] == 'h20-3' else 'h20'
    src = relay_host + ':' + event['checkpoint']
    dst = 'a100:' + str(HERE / 'incoming' / name / '9000')
    spec = dict(name=name, source=src, destination=dst,
                training_host=HOSTS[event['source_host']], relay_alias=relay_host)
    return r'''from pathlib import Path
import datetime,fcntl,json,os,subprocess,time
spec=SPEC_VALUE
root=Path.home()/'workspace/fore/relay/coverage_return_20261109'
job=root/'jobs'/spec['name'];job.mkdir(parents=True,exist_ok=True)
def now():return datetime.datetime.now(datetime.timezone.utc).isoformat()
def put(value):
 value.update(training_host=spec['training_host'],relay_alias=spec['relay_alias'])
 p=job/'CURRENT.json';q=p.with_name(p.name+'.'+str(os.getpid())+'.partial');q.write_text(json.dumps(value)+'\n');q.replace(p)
lock=(job/'job.lock').open('a')
try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
except BlockingIOError:raise SystemExit(0)
p=job/'CURRENT.json';old=json.loads(p.read_text()) if p.exists() else {}
if old.get('status')=='COMPLETE':raise SystemExit(0)
attempt=old.get('attempt',0)+1
if attempt>3:
 put(dict(status='FAILED_FINAL',utc=now(),attempt=attempt-1,source=spec['source']));raise SystemExit(1)
global_lock=(root/'copy.lock').open('a')
try:fcntl.flock(global_lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
except BlockingIOError:
 put(dict(status='WAIT_COPY_SLOT',utc=now(),attempt=old.get('attempt',0)));raise SystemExit(0)
try:
 put(dict(status='RUNNING',utc=now(),pid=os.getpid(),attempt=attempt,source=spec['source'],destination=spec['destination']))
 command=[str(Path.home()/'.local/bin/fore-run'),'--','python3',str(Path.home()/'workspace/fore/relay/relay_copy.py'),spec['source'],spec['destination'],'--batch-gb','0.5','--exclude','train_state/*']
 with (job/('relay_attempt'+str(attempt)+'.log')).open('a') as log:
  child=subprocess.Popen(command,stdout=log,stderr=subprocess.STDOUT,pass_fds=(lock.fileno(),global_lock.fileno()))
  while child.poll() is None:
   put(dict(status='RUNNING',utc=now(),pid=os.getpid(),relay_pid=child.pid,attempt=attempt,source=spec['source'],destination=spec['destination']))
   time.sleep(20)
 put(dict(status='COMPLETE' if child.returncode==0 else 'FAILED',utc=now(),returncode=child.returncode,attempt=attempt,source=spec['source'],destination=spec['destination'],verification='relay_copy source/destination SHA256 per file'))
except Exception as ex:put(dict(status='FAILED',utc=now(),attempt=attempt,error=repr(ex)))
'''.replace('SPEC_VALUE', repr(spec))


def copy_status(name):
    program = ('from pathlib import Path;import json;p=Path.home()/"workspace/fore/relay/coverage_return_20261109/jobs"/'
        + repr(name) + '/"CURRENT.json";d=json.loads(p.read_text()) if p.exists() else {};'
        + 'd["pid_alive"]=(Path("/proc",str(d.get("pid",-1))).exists() if d.get("status")=="RUNNING" else False);print(json.dumps(d))')
    return remote('workstation', program)


def start_copy(job, event):
    program = workstation_program(job, event)
    launch = ('from pathlib import Path;import subprocess,json;h=Path.home()/"workspace/fore/relay/coverage_return_20261109/jobs"/'
        + repr(job['name']) + ';h.mkdir(parents=True,exist_ok=True);p=h/"run.py";p.write_text('
        + repr(program) + ');q=subprocess.Popen(["/usr/bin/python3","-B",str(p)],stdin=subprocess.DEVNULL,stdout=(h/"launch.log").open("a"),stderr=subprocess.STDOUT,start_new_session=True);print(json.dumps(dict(pid=q.pid)))')
    return remote('workstation', launch, purpose='deploy')


def inventory(root):
    return {str(p.relative_to(root)): p.stat().st_size for p in root.rglob('*')
            if p.is_file() and 'train_state' not in p.relative_to(root).parts}


def promote(job, event, state):
    directory = HERE / 'jobs' / job['name']
    stage = HERE / 'incoming' / job['name'] / '9000'
    destination = E / 'checkpoints/pi05_aloha_full_base' / job['name'] / '9000'
    if state.get('status') != 'COMPLETE' or state.get('returncode') != 0:
        raise ValueError('Verified relay has not completed')
    program = ('from pathlib import Path;import json;p=Path(' + repr(event['checkpoint']) + ');'
        + 'print(json.dumps({str(f.relative_to(p)):f.stat().st_size for f in p.rglob("*") if f.is_file() and "train_state" not in f.relative_to(p).parts}))')
    expected = remote(HOSTS[event['source_host']], program)
    target = destination if destination.exists() else stage
    for required in ['params/_METADATA', '_CHECKPOINT_METADATA']:
        if not (target / required).is_file():
            raise FileNotFoundError(target / required)
    if not (target / 'assets').is_dir() or not any((target / 'assets').rglob('*')):
        raise FileNotFoundError(target / 'assets')
    if any(p.is_symlink() for p in target.rglob('*')):
        raise ValueError('Checkpoint transfer must contain physical files')
    actual = inventory(target)
    if actual != expected:
        raise ValueError('Relayed checkpoint inventory differs from immutable source')
    if destination.exists() and not read(directory / 'PROMOTING.json'):
        raise FileExistsError('Unrelated destination exists; preserve it: ' + str(destination))
    put(directory / 'PROMOTING.json', dict(utc=now(), source=event['checkpoint'], destination=str(destination), file_sizes=expected))
    if not destination.exists():
        destination.parent.mkdir(parents=True, exist_ok=True)
        stage.rename(destination)
    put(directory / 'VERIFIED.json', dict(status='PARAMS_ASSETS_PROMOTED', utc=now(),
        checkpoint=str(destination), source=event['checkpoint'], event=event, relay=state,
        files=len(actual), bytes=sum(actual.values()),
        verification='Existing relay_copy source/destination per-file SHA256; final source/destination inventory; atomic directory promotion',
        inventory_sha256=hashlib.sha256(json.dumps(actual, sort_keys=True).encode()).hexdigest()))


def run(poll_host):
    HERE.mkdir(parents=True, exist_ok=True)
    with (HERE / 'watch.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        while True:
            # One copy lock and one watcher serve the existing batch plus IOQ.
            jobs = read(TRAIN / 'REGISTRY.json')['jobs']
            jobs += read(E / 'training/textquery_20261109/REGISTRY.json').get('jobs', [])
            jobs += read(E / 'training/nocf_20261110/REGISTRY.json').get('jobs', [])
            if len({j['name'] for j in jobs}) != len(jobs):
                raise ValueError('Duplicate model across return registries')
            states = {}
            try:
                events = list_events(poll_host)
            except Exception as ex:
                put(HERE / 'CURRENT.json', dict(status='WAIT_EXISTING_CONNECTION', utc=now(), error=repr(ex), new_authentication=False))
                time.sleep(30)
                continue
            for job in jobs:
                if job.get('dispatch_paused'):
                    states[job['name']] = 'PAUSED_BY_USER'
                    continue
                directory = HERE / 'jobs' / job['name']
                if read(directory / 'VERIFIED.json'):
                    states[job['name']] = 'VERIFIED'
                    continue
                event = events.get(job['name'])
                if not event:
                    states[job['name']] = 'WAIT_FINAL_CHECKPOINT'
                    continue
                try:
                    validate_event(event, job)
                    put(directory / 'EVAL_READY.json', event)
                    state = copy_status(job['name'])
                    if state.get('status') == 'COMPLETE':
                        promote(job, event, state)
                        states[job['name']] = 'VERIFIED'
                    elif state.get('status') == 'FAILED_FINAL':
                        states[job['name']] = 'FAILED_RELAY'
                        put(directory / 'NEEDS_ATTENTION.json', dict(utc=now(), relay=state))
                    elif state.get('status') == 'RUNNING' and state.get('pid_alive'):
                        states[job['name']] = 'RELAY_RUNNING'
                    else:
                        launched = start_copy(job, event)
                        put(directory / 'RELAY_STARTED.json', dict(utc=now(), **launched))
                        states[job['name']] = 'RELAY_STARTED'
                except Exception as ex:
                    states[job['name']] = 'WAIT_RELAY_OR_VERIFICATION'
                    put(directory / 'LAST_ERROR.json', dict(utc=now(), error=repr(ex), new_authentication=False))
            put(HERE / 'CURRENT.json', dict(status='RUNNING_OR_WAITING', utc=now(), jobs=states,
                                           authentication='Existing fore-remote/fore-run connections only'))
            if all(value in ('VERIFIED', 'FAILED_RELAY') for value in states.values()):
                put(HERE / 'ALL_TERMINAL.json', dict(utc=now(), jobs=states))
                return
            time.sleep(30)


def supervise(poll_host):
    with (HERE / 'supervisor.lock').open('a') as guard:
        fcntl.flock(guard, fcntl.LOCK_EX | fcntl.LOCK_NB)
        for attempt in range(4):
            with (HERE / f'watch_{time.time_ns()}.log').open('x') as log:
                child = subprocess.Popen(['/usr/bin/python3', '-B', '-u', str(Path(__file__)), '--poll-host', poll_host],
                    stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
            born = time.time()
            while child.poll() is None:
                current = HERE / 'CURRENT.json'
                stamp = current.stat().st_mtime if current.exists() else born
                if time.time() - max(born, stamp) > 1200:
                    child.terminate()
                    try:
                        child.wait(timeout=10)
                    except subprocess.TimeoutExpired:
                        child.kill(); child.wait()
                    break
                put(HERE / 'WATCH.json', dict(utc=now(), pid=child.pid, restart=attempt))
                time.sleep(20)
            if child.returncode == 0:
                return
        put(HERE / 'NEEDS_ATTENTION.json', dict(status='RETURN_WATCH_STOPPED', utc=now(), workers_retained=True))


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--poll-host', choices=['h20-1', 'h20-2', 'h20-3', 'h20-4'], default='h20-3')
    p.add_argument('--supervise', action='store_true')
    args = p.parse_args()
    supervise(args.poll_host) if args.supervise else run(args.poll_host)
