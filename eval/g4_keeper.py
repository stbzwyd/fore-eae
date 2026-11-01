"""Durable single-process supervisor for idempotent G4 services.

keeper.sh [--adopt-pid PID] NAME HEARTBEAT MAX_STALE_SECONDS -- COMMAND ...
Only the exact owned service PID is signalled. GPU children are managed by their
service, never discovered or killed by this supervisor. Run via setsid nohup.
"""
import argparse
import datetime as dt
import fcntl
import hashlib
import json
import os
from pathlib import Path
import signal
import socket
import subprocess
import time

RUN = Path(__file__).resolve().parents[1]


def now():
    return dt.datetime.now(dt.timezone.utc).isoformat()


def atomic(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + f'.{os.getpid()}.tmp')
    with temp.open('w') as out:
        json.dump(value, out, indent=2, ensure_ascii=False); out.write('\n')
        out.flush(); os.fsync(out.fileno())
    os.replace(temp, path)


def identity(pid):
    try:
        root = Path('/proc') / str(pid)
        fields = (root / 'stat').read_text().rsplit(')', 1)[1].split()
        return dict(pid=pid, start_ticks=int(fields[19]), uid=root.stat().st_uid,
                    state=fields[0], argv=[v.decode() for v in (root / 'cmdline').read_bytes().split(b'\0') if v])
    except (FileNotFoundError, ProcessLookupError):
        return None


def same_process(pinned, current):
    return bool(current and current.get('state') not in ('Z', 'X') and
                all(current.get(k) == pinned.get(k) for k in ('pid', 'start_ticks', 'uid', 'argv')))


def find_owned_service(command):
    found=[]
    for path in Path('/proc').iterdir():
        if not path.name.isdigit():continue
        try:info=identity(int(path.name))
        except (OSError,ValueError):continue
        if info and info['uid']==os.getuid() and info['state'] not in ('Z','X') and info['argv']==command:
            found.append(info)
    if len(found)>1:
        raise ValueError('multiple exact owned service commands; refusing duplicate launch')
    return found[0] if found else None


def signal_exact(pinned, sig):
    if pinned.get('uid') != os.getuid():
        raise ValueError('refusing to signal another user')
    if not same_process(pinned, identity(pinned['pid'])):
        return False
    try:
        fd = os.pidfd_open(pinned['pid'])
    except ProcessLookupError:
        return False
    try:
        if not same_process(pinned, identity(pinned['pid'])):
            return False
        signal.pidfd_send_signal(fd, sig)
        return True
    finally:
        os.close(fd)


def heartbeat_age(path, launched_at, current=None):
    current = time.time() if current is None else current
    try:
        # Parse too: a repeatedly touched malformed JSON is not a heartbeat.
        value = json.loads(Path(path).read_text())
        if not isinstance(value, dict):
            raise ValueError('heartbeat must be an object')
        mtime = Path(path).stat().st_mtime
        for key in ('heartbeat_utc', 'last_poll_utc', 'updated_utc', 'time_utc', 'utc'):
            if value.get(key) is not None:
                raw = value[key]
                mtime = float(raw) if isinstance(raw, (int, float)) else dt.datetime.fromisoformat(str(raw).replace('Z', '+00:00')).timestamp()
                break
    except (OSError, ValueError):
        mtime = launched_at
    return max(0., current - max(launched_at, mtime))


def recent_restarts(timestamps, current):
    return [stamp for stamp in timestamps if current - stamp < 3600]


def emit(directory, name, kind, detail):
    row = dict(utc=now(), host=socket.gethostname(), keeper_pid=os.getpid(), name=name, event=kind, detail=detail)
    with (directory / 'events.jsonl').open('a') as out:
        out.write(json.dumps(row, ensure_ascii=False)+'\n'); out.flush(); os.fsync(out.fileno())
    progress = RUN / 'docs/G4_PROGRESS.md'
    lock = RUN / 'validation/g4_weekend_monitor/progress.lock'
    lock.parent.mkdir(parents=True, exist_ok=True)
    with lock.open('a+') as handle:
        fcntl.flock(handle, fcntl.LOCK_EX)
        with progress.open('a') as out:
            out.write(f'\n\n### {kind} {name} — {row["utc"]}\n\n{detail}\n')
            out.flush(); os.fsync(out.fileno())
    print(json.dumps(row, ensure_ascii=False), flush=True)


def run(args):
    if not args.command:
        raise ValueError('service command is required')
    if args.command[0] == '--':
        args.command.pop(0)
    if not args.command:
        raise ValueError('empty service command')
    if not args.name.replace('_', '').replace('-', '').isalnum():
        raise ValueError('name must contain letters, digits, underscore or dash')
    directory = args.state_dir or RUN / 'validation/keepers' / args.name
    directory.mkdir(parents=True, exist_ok=True)
    config = dict(command=args.command, heartbeat=str(args.heartbeat.resolve()), max_stale_s=args.max_stale_s)
    config_hash = hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest()
    state_path = directory / 'state.json'
    with (directory / 'keeper.lock').open('a+') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        previous = json.loads(state_path.read_text()) if state_path.exists() else {}
        if previous and previous.get('config_sha256') != config_hash:
            raise ValueError('keeper configuration changed; use a new service name')
        restarts = previous.get('restart_timestamps', [])
        pinned = previous.get('child')
        launched_at = previous.get('launched_at_epoch', time.time())
        child = None
        if args.adopt_pid:
            pinned = identity(args.adopt_pid)
            if not pinned or pinned['uid'] != os.getuid() or pinned['argv'] != args.command:
                raise ValueError('adopt PID is not this exact owned command')
            emit(directory, args.name, 'keeper 接管', f'PID={pinned["pid"]}，不重启现有进程。')
        elif pinned and not same_process(pinned, identity(pinned['pid'])):
            pinned = None
        if not pinned:
            # Covers a keeper crash after Popen but before its first durable state.
            pinned = find_owned_service(args.command)
        initial = not previous and not pinned
        while True:
            current = time.time()
            alive = bool(pinned and same_process(pinned, identity(pinned['pid'])))
            age = heartbeat_age(args.heartbeat, launched_at, current)
            if not alive or age > args.max_stale_s:
                reason = 'process exited' if not alive else f'heartbeat age {age:.1f}s > {args.max_stale_s}s'
                if alive:
                    signal_exact(pinned, signal.SIGTERM)
                    deadline = time.monotonic()+15
                    while same_process(pinned, identity(pinned['pid'])) and time.monotonic() < deadline:
                        time.sleep(.25)
                    signal_exact(pinned, signal.SIGKILL)
                if child is not None:
                    try:
                        child.wait(timeout=1)
                    except subprocess.TimeoutExpired:
                        pass
                discovered=find_owned_service(args.command)
                if discovered:
                    pinned=discovered
                    atomic(state_path,dict(previous,status='ADOPTING',name=args.name,host=socket.gethostname(),keeper_pid=os.getpid(),
                        heartbeat_utc=now(),config_sha256=config_hash,command=args.command,heartbeat_path=str(args.heartbeat.resolve()),
                        child=pinned,launched_at_epoch=launched_at,restart_timestamps=restarts))
                    time.sleep(args.interval)
                    continue
                restarts = recent_restarts(restarts, current)
                if not initial:
                    if len(restarts) >= 5:
                        emit(directory, args.name, 'keeper 放弃', f'1小时内已重启5次，第6次需要人工判断。原因：{reason}')
                        atomic(state_path, dict(status='GAVE_UP', name=args.name, host=socket.gethostname(), keeper_pid=os.getpid(),
                            heartbeat_utc=now(), config_sha256=config_hash, command=args.command, child=pinned,
                            restart_timestamps=restarts, error=reason))
                        return 2
                    restarts.append(current)
                stamp = dt.datetime.now(dt.timezone.utc).strftime('%Y%m%dT%H%M%S.%fZ')
                logfile = directory / f'service_{stamp}.log'
                env = dict(os.environ, OMP_NUM_THREADS='8')
                with logfile.open('x') as out:
                    child = subprocess.Popen(args.command, cwd=RUN, env=env, stdin=subprocess.DEVNULL,
                                             stdout=out, stderr=subprocess.STDOUT, start_new_session=True)
                pinned = identity(child.pid)
                if pinned is None:
                    pinned = dict(pid=child.pid, uid=os.getuid(), start_ticks=-1, argv=args.command)
                launched_at = current
                # Persist identity before logging through a possibly slow filesystem.
                atomic(state_path,dict(status='STARTING',name=args.name,host=socket.gethostname(),keeper_pid=os.getpid(),
                    heartbeat_utc=now(),config_sha256=config_hash,command=args.command,heartbeat_path=str(args.heartbeat.resolve()),
                    child=pinned,launched_at_epoch=launched_at,restart_timestamps=restarts))
                emit(directory, args.name, 'keeper 启动' if initial else 'keeper 重启',
                     f'PID={child.pid}，原因：{reason}，日志：{logfile}')
                initial = False
                age = 0
            atomic(state_path, dict(status='RUNNING', name=args.name, host=socket.gethostname(), keeper_pid=os.getpid(),
                keeper_identity=identity(os.getpid()), heartbeat_utc=now(), service_heartbeat_age_s=age,
                config_sha256=config_hash, command=args.command, heartbeat_path=str(args.heartbeat.resolve()),
                child=pinned, launched_at_epoch=launched_at,
                restart_timestamps=restarts))
            time.sleep(args.interval)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--adopt-pid', type=int)
    parser.add_argument('--interval', type=float, default=120.)
    parser.add_argument('--state-dir', type=Path)
    parser.add_argument('name')
    parser.add_argument('heartbeat', type=Path)
    parser.add_argument('max_stale_s', type=float)
    parser.add_argument('command', nargs=argparse.REMAINDER)
    args = parser.parse_args()
    if args.interval <= 0 or args.max_stale_s <= 0:
        parser.error('interval and heartbeat deadline must be positive')
    try:
        return run(args)
    except (ValueError, OSError) as error:
        print(json.dumps(dict(status='KEEPER_ERROR', error=str(error), utc=now())), flush=True)
        return 2


if __name__ == '__main__':
    raise SystemExit(main())
