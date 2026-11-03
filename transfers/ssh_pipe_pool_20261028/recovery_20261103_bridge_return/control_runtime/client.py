"""SSH-pipe CLI and drop-in ssh command adapter for explicitly selected jobs."""
import argparse
import json
import os
from pathlib import Path
import shlex
import socket
import sys
import threading
from agent import CHUNK, read_frame, write_frame

HERE = Path(__file__).resolve().parent


def request(socket_path, spec, stdin=None, stdout=None, stderr=None):
    stdin = stdin if stdin is not None else sys.stdin.buffer
    stdout = stdout if stdout is not None else sys.stdout.buffer
    stderr = stderr if stderr is not None else sys.stderr.buffer
    connection = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    connection.connect(str(socket_path))
    stream = connection.makefile('rwb', buffering=0)
    lock = threading.Lock()
    stopped = threading.Event()
    write_frame(stream, lock, b'Q', 0, json.dumps(spec).encode())

    def input_pump():
        try:
            if spec.get('action') != 'status':
                while not stopped.is_set():
                    # read1/os.read avoids waiting for 64KiB when a source ACK
                    # is one JSON line and the child remains interactive.
                    try:
                        block = os.read(stdin.fileno(), CHUNK)
                    except (AttributeError, OSError):
                        block = stdin.read(CHUNK)
                    if not block:
                        break
                    write_frame(stream, lock, b'I', 0, block)
            write_frame(stream, lock, b'F', 0)
        except (OSError, ValueError):
            pass

    threading.Thread(target=input_pump, daemon=True).start()
    try:
        while True:
            kind, _, data = read_frame(stream)
            if kind == b'O':
                stdout.write(data); stdout.flush()
            elif kind == b'R':
                stderr.write(data); stderr.flush()
            elif kind == b'X':
                rc = json.loads(data)['returncode']
                return rc if rc >= 0 else 128 - rc
            else:
                raise ValueError('Invalid pool response')
    finally:
        stopped.set()
        connection.shutdown(socket.SHUT_RDWR)
        stream.close(); connection.close()


def parse_ssh(argv, routes):
    """Select a registered command only. Forwarding/masters/PTY stay real SSH."""
    target = control = None
    i = 0
    takes_argument = set('Bb cDEeFIiJLlmOopQRSWw'.replace(' ', ''))
    while i < len(argv):
        arg = argv[i]
        if arg == '--':
            i += 1
            break
        if not arg.startswith('-') or arg == '-':
            break
        if arg in ('-M', '-N', '-f', '-fN', '-O', '-D', '-L', '-R', '-W', '-t', '-tt'):
            return None
        if arg == '-S':
            control = argv[i + 1]; i += 2; continue
        if arg.startswith('-S') and len(arg) > 2:
            control = arg[2:]; i += 1; continue
        if len(arg) >= 2 and arg[1] in takes_argument:
            i += 2 if len(arg) == 2 else 1
        else:
            i += 1
    if i >= len(argv):
        return None
    target = argv[i]; tail = argv[i + 1:]
    if not tail:
        return None
    for route in routes:
        if (control is not None and control in route.get('ssh_sockets', [])) or (
                control is None and target in route.get('aliases', [])):
            command = ' '.join(tail)  # OpenSSH concatenates command arguments.
            purpose = 'weight_source' if ('source_ack' in command or ' emit ' in command) else (
                'weight_destination' if ' receive ' in command else 'unclassified')
            return dict(endpoint=route['endpoint'], command=command, purpose=purpose)
    return None


def main():
    config_path = os.environ.get('FORE_PIPE_CONFIG', str(HERE / 'config.json'))
    cfg = json.loads(Path(config_path).read_text())
    if len(sys.argv) > 1 and sys.argv[1] == '--ssh':
        raw = sys.argv[2:]
        spec = parse_ssh(raw, cfg.get('routes', []))
        if spec is None:
            os.execv('/usr/bin/ssh', ['/usr/bin/ssh', *raw])
        if spec['purpose'] == 'unclassified':
            spec['purpose'] = os.environ.get('FORE_PIPE_PURPOSE', 'unclassified')
            if spec['purpose'] == 'unclassified':
                try:
                    parent = Path('/proc') / str(os.getppid()) / 'cmdline'
                    argv = parent.read_bytes().decode().split('\0')
                    mapping = cfg.get('purpose_by_program', {})
                    spec['purpose'] = next((mapping[x] for x in argv if x in mapping), 'unclassified')
                except OSError:
                    pass
    else:
        parser = argparse.ArgumentParser(description=__doc__)
        parser.add_argument('endpoint', nargs='?')
        parser.add_argument('--status', action='store_true')
        parser.add_argument('--purpose', default='manual', choices=['status', 'deploy', 'manual', 'weight_source', 'weight_destination'])
        parser.add_argument('--command')
        parser.add_argument('--timeout-seconds', type=float, default=None)
        args = parser.parse_args()
        if args.status:
            spec = dict(action='status')
        else:
            if not args.endpoint or not args.command:
                parser.error('endpoint and --command required')
            spec = dict(endpoint=args.endpoint, command=args.command, purpose=args.purpose)
            if args.timeout_seconds is not None:
                if args.timeout_seconds <= 0:
                    parser.error('--timeout-seconds must be positive')
                spec['timeout_seconds'] = args.timeout_seconds
            forwarded = cfg.get('forwarded_endpoints', {}).get(args.endpoint)
            if forwarded:
                spec['endpoint'] = forwarded['gateway']
                spec['command'] = shlex.join([forwarded['cli'], args.endpoint,
                                              '--purpose', args.purpose, '--command', args.command]
                                             +(['--timeout-seconds', str(args.timeout_seconds)] if args.timeout_seconds is not None else []))
    try:
        return request(cfg['socket'], spec)
    except (OSError, EOFError, ValueError) as error:
        print('SSH pipe paused; no new login attempted: ' + str(error), file=sys.stderr)
        return 255


if __name__ == '__main__':
    raise SystemExit(main())
