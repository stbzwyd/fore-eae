#!/usr/bin/python3
"""Explicit, one-attempt activation after the workstation restores port22022.

Default is a local-only preview. No port polling or reconnect loop is installed.
"""
import argparse
import datetime
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

HERE = Path(__file__).resolve().parent
PUBLIC_ENTRY = Path('/home/yandong.wang/.local/bin/fore-remote')


def utc():
    return datetime.datetime.now(datetime.timezone.utc).isoformat()


def atomic(name, value):
    p = HERE / name
    temp = p.with_name(p.name + '.tmp')
    temp.write_text(json.dumps(value, indent=2) + '\n')
    os.replace(temp, p)


def bridge_listening():
    # Read kernel listener tables only; do not connect to the forwarded port.
    for table in ('/proc/net/tcp', '/proc/net/tcp6'):
        for row in Path(table).read_text().splitlines()[1:]:
            parts = row.split()
            if parts[3] == '0A' and int(parts[1].rsplit(':', 1)[1], 16) == 22022:
                return True
    return False


def call(lane, arguments, seconds=35):
    env = dict(os.environ, FORE_PIPE_CONFIG=str(HERE / f'config.{lane}.json'),
               PYTHONDONTWRITEBYTECODE='1')
    start = time.monotonic()
    result = subprocess.run(
        ['/usr/bin/python3', '-B', str(HERE.parent / 'client.py'), *arguments],
        stdin=subprocess.DEVNULL, capture_output=True, text=True,
        timeout=seconds, env=env)
    return dict(seconds=time.monotonic()-start, returncode=result.returncode,
                stdout=result.stdout, stderr=result.stderr)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--execute', action='store_true')
    args = parser.parse_args()
    preparation = json.loads((HERE / 'PREPARATION.json').read_text())
    ready = bridge_listening()
    if not args.execute:
        print(json.dumps(dict(status='LOCAL_PREVIEW_ONLY', bridge22022_listening=ready,
                              attempted=(HERE/'ATTEMPT.json').exists(), network_attempted=False)))
        return 0
    if not ready:
        print(json.dumps(dict(status='WAIT_BRIDGE22022_NO_ATTEMPT', network_attempted=False)))
        return 2
    for row in preparation['old_lanes'].values():
        state = json.loads(Path(row['path']).read_text())
        if state['active'] != 0 or state['status'] != 'MANUAL_RECOVERY_REQUIRED':
            raise RuntimeError('Old generation no longer inactive/failed; inspect before replacement')
    if not PUBLIC_ENTRY.is_symlink() or os.readlink(PUBLIC_ENTRY) != preparation['old_entry']['target']:
        raise RuntimeError('Public CLI changed since preparation; do not overwrite another repair')
    for relative, expected in preparation['runtime_sha256'].items():
        if hashlib.sha256((HERE/relative).read_bytes()).hexdigest() != expected:
            raise RuntimeError('Prepared runtime changed: '+relative)
    for lane in ('control', 'weight'):
        config = json.loads((HERE/f'config.{lane}.json').read_text())
        if Path(config['socket']).exists() or Path(config['state_dir']).exists():
            raise RuntimeError('This generation has already started; never retry authentication')
        ssh = config['endpoints']['workstation']['ssh']
        if not all(x in ssh for x in ('BatchMode=yes', 'ConnectionAttempts=1',
                                     'PasswordAuthentication=no', 'KbdInteractiveAuthentication=no')):
            raise RuntimeError('Missing one-attempt/noninteractive SSH constraints')
    # Durable one-shot marker before any broker or SSH can start.
    with (HERE/'ATTEMPT.json').open('x') as f:
        json.dump(dict(utc=utc(), trigger='explicit --execute', automatic_retry=False), f)
        f.write('\n')
    receipt = dict(status='STARTING_ONCE', utc=utc(), lanes={}, old_processes_signalled=False,
                   h20_authentication_started=False, public_entry_switched=False)
    try:
        for lane in ('control', 'weight'):
            config = json.loads((HERE/f'config.{lane}.json').read_text())
            with (HERE/f'{lane}.broker.log').open('xb') as log:
                process = subprocess.Popen(
                    ['/usr/bin/python3', '-u', '-B', str(HERE/f'{lane}_runtime/pool.py'),
                     '--config', str(HERE/f'config.{lane}.json')],
                    stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
                    start_new_session=True)
            receipt['lanes'][lane] = dict(broker_pid=process.pid, config=str(HERE/f'config.{lane}.json'))
            atomic('DEPLOYMENT.json', receipt)
            for _ in range(100):
                if Path(config['socket']).is_socket():
                    break
                if process.poll() is not None:
                    raise RuntimeError(lane+' broker exited before listening')
                time.sleep(.05)
            if not Path(config['socket']).is_socket():
                raise RuntimeError(lane+' broker did not create its local socket')
            warmup = call(lane, ['workstation', '--purpose', 'status', '--command',
                                 'printf BRIDGE_RETURN_'+lane.upper()])
            receipt['lanes'][lane]['warmup'] = warmup
            if warmup['returncode'] or warmup['stdout'] != 'BRIDGE_RETURN_'+lane.upper():
                raise RuntimeError(lane+' sole connection failed; no retry')
            status = call(lane, ['--status'], seconds=8)
            receipt['lanes'][lane]['status'] = json.loads(status['stdout'])
            endpoint = receipt['lanes'][lane]['status']['endpoints']['workstation']
            if endpoint['ssh_starts'] != 1 or endpoint['status'] != 'CONNECTED':
                raise RuntimeError(lane+' did not confirm one connected attempt')
            atomic('DEPLOYMENT.json', receipt)
        # Reuse the original basic CLI framing; no unsupported timeout flags.
        router = HERE/'fore_remote_router.py'
        router.chmod(0o755)
        temp = PUBLIC_ENTRY.with_name('fore-remote.bridge-return-20261103')
        if temp.exists() or temp.is_symlink():
            raise RuntimeError('Temporary entry already exists')
        if os.readlink(PUBLIC_ENTRY) != preparation['old_entry']['target']:
            raise RuntimeError('CLI changed while new lanes warmed up')
        temp.symlink_to(router)
        os.replace(temp, PUBLIC_ENTRY)
        receipt.update(status='ACTIVE_DUAL_LANE', public_entry_switched=True,
                       switched_utc=utc(), router=str(router))
        atomic('DEPLOYMENT.json', receipt)
        print(json.dumps(receipt, indent=2))
        return 0
    except Exception as error:
        receipt.update(status='FAILED_NO_RETRY', error=repr(error), failed_utc=utc())
        atomic('DEPLOYMENT.json', receipt)
        print(json.dumps(receipt, indent=2))
        return 1


if __name__ == '__main__':
    raise SystemExit(main())
