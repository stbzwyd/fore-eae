"""Local shared command broker. Durable one-attempt SSH sessions; no reconnect."""
import argparse
import base64
import collections
import datetime as dt
import fcntl
import hashlib
import json
import os
import queue
from pathlib import Path
import select
import shlex
import socket
import struct
import subprocess
import sys
import threading
import time
import uuid
from agent import CHUNK, PROTOCOL, read_frame, write_frame


def atomic(path, value):
    path = Path(path)
    temp = path.with_name(path.name + '.' + uuid.uuid4().hex + '.tmp')
    with temp.open('w') as output:
        output.write(json.dumps(value, indent=2) + '\n')
        output.flush(); os.fsync(output.fileno())
    os.replace(temp, path)


class CommandChannel:
    """A slow/dead local RPC cannot own the shared receiver or endpoint lock."""
    def __init__(self, owner, ident, stream, timeout=None):
        self.owner, self.ident, self.stream = owner, ident, stream
        self.credit = threading.Semaphore(16)
        self.done = threading.Event()
        self.remote_done = threading.Event()
        self.outgoing = queue.Queue(maxsize=64)
        self.started = time.monotonic()
        self.deadline = self.started + float(timeout) if timeout is not None else None
        self.eof_sent = False
    def start(self):
        threading.Thread(target=self.write_output, daemon=True).start()
        threading.Thread(target=self.watch_peer, daemon=True).start()

    def finish(self, reason=None):
        if self.done.is_set():
            return
        self.done.set()
        self.credit.release()  # wake a handler waiting for remote stdin space
        with self.owner.lock:
            if self.owner.pending.get(self.ident) is self:
                self.owner.pending.pop(self.ident, None)
            if reason:
                self.owner.counts['cancelled'] += 1
                self.owner.record('REQUEST_CANCELLED', request_id=self.ident, reason=reason)
        if reason:
            # This is only the caller's Unix socket. Never signal SSH, remote
            # commands, process groups, training or detached deployment workers.
            try:
                self.stream._sock.shutdown(socket.SHUT_RDWR)
            except (AttributeError, OSError):
                pass

    def relay(self, kind, data):
        if self.done.is_set():
            return
        try:
            self.outgoing.put_nowait((kind, data))
        except queue.Full:
            self.finish('Caller output backpressure exceeded4MiB; RPC failed, not successful truncation')

    def write_output(self):
        try:
            while not self.done.is_set():
                try:
                    kind, data = self.outgoing.get(timeout=.1)
                except queue.Empty:
                    continue
                write_frame(self.stream, threading.Lock(), kind, self.ident, data)
                if kind == b'X':
                    self.finish()
                    return
        except (OSError, ValueError):
            self.finish('Caller disconnected during output')

    def watch_peer(self):
        poller = select.poll()
        closed = select.POLLHUP | select.POLLERR | getattr(select, 'POLLRDHUP', 0)
        try:
            poller.register(self.stream.fileno(), closed)
            while not self.done.wait(.05):
                if self.deadline is not None and time.monotonic() >= self.deadline:
                    self.finish('Explicit RPC timeout expired')
                    return
                if any(flags & closed for _, flags in poller.poll(0)):
                    self.finish('Caller disconnected')
                    return
        except (OSError, ValueError):
            self.finish('Caller socket closed')


class Endpoint:
    def __init__(self, name, config, home, launcher=subprocess.Popen):
        self.name, self.config, self.home = name, config, Path(home)
        self.launcher = launcher
        self.lock, self.write_lock = threading.RLock(), threading.Lock()
        self.ready = threading.Event()
        self.proc, self.error, self.hello = None, None, None
        self.started = False
        self.ident = 0
        self.pending = {}
        self.counts = collections.Counter()
        self.ledger = self.home / (name + '.json')
        self.history = self.home / (name + '.jsonl')
        self.starts = 0
        self.receiver_thread = self.stderr_thread = self.heartbeat_thread = None
        if self.ledger.exists():
            old = json.loads(self.ledger.read_text())
            self.started = True
            self.starts = old.get('ssh_starts', 0)
            self.error = 'Previous session attempt exists; explicit manual recovery required'
            self.ready.set()

    def stats(self):
        with self.lock:
            return dict(endpoint=self.name, ssh_starts=self.starts,
                        ssh_pid=self.proc.pid if self.proc else None,
                        status='MANUAL_RECOVERY_REQUIRED' if self.error else ('CONNECTED' if self.hello else 'NOT_STARTED'),
                        error=self.error, hello=self.hello, calls=dict(self.counts),
                        active=len(self.pending), automatic_reconnect=False)

    def record(self, event, **facts):
        with self.lock:
            row = dict(at=dt.datetime.now(dt.timezone.utc).isoformat(), endpoint=self.name,
                       event=event, **facts)
            with self.history.open('a') as output:
                output.write(json.dumps(row) + '\n')
            atomic(self.ledger, self.stats())

    def fail(self, reason):
        with self.lock:
            if self.error:
                return
            self.error = reason
            for ident, channel in list(self.pending.items()):
                channel.relay(b'R', ('SSH pipe paused: ' + reason + '\n').encode())
                channel.relay(b'X', b'{"returncode":255}')
            self.pending.clear()
            self.ready.set()
            self.record('TRANSPORT_STOPPED', reason=reason)

    def start(self):
        with self.lock:
            if self.proc is not None and self.proc.poll() is not None and not self.error:
                self.fail('SSH process exited; no automatic reconnect')
            if self.started:
                pass
            else:
                self.started = True
                # Intent is durable BEFORE Popen, so a broker restart cannot
                # silently authenticate a second connection.
                self.record('INTENT_BEFORE_SSH')
                try:
                    cfg = self.config
                    if cfg.get('socket'):
                        if not Path(cfg['socket']).is_socket():
                            raise RuntimeError('Existing authenticated master absent: ' + cfg['socket'])
                    code = Path(__file__).with_name('agent.py').read_bytes()
                    sha = hashlib.sha256(code).hexdigest()
                    nonce = uuid.uuid4().hex
                    bootstrap = ('import base64;ns={"__name__":"fore_pipe_agent"};'
                                 'exec(base64.b64decode(' + repr(base64.b64encode(code).decode()) + '),ns);'
                                 'ns["agent_main"](' + repr(nonce) + ',' + repr(sha) + ')')
                    remote = shlex.join(['python3', '-u', '-c', bootstrap])
                    argv = list(cfg['ssh']) + [remote]
                    self.starts += 1
                    self.record('SSH_START', argv_sha256=hashlib.sha256(json.dumps(argv).encode()).hexdigest())
                    self.proc = self.launcher(argv, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                              stderr=subprocess.PIPE, bufsize=0)
                    self.receiver_thread = threading.Thread(target=self.receive, args=(nonce, sha), daemon=True)
                    self.stderr_thread = threading.Thread(target=self.drain_stderr, daemon=True)
                    self.receiver_thread.start(); self.stderr_thread.start()
                    self.heartbeat_thread = threading.Thread(target=self.keepalive, daemon=True)
                    self.heartbeat_thread.start()
                except Exception as error:
                    self.fail(type(error).__name__ + ': ' + str(error))
        if not self.ready.wait(25):
            self.fail('Agent handshake timeout; no automatic retry')
            if self.proc and self.proc.poll() is None:
                self.proc.terminate()
        if self.error:
            raise RuntimeError(self.error)

    def drain_stderr(self):
        # SSH diagnostics only; command stderr travels as framed data to caller.
        path = self.home / (self.name + '.transport.log')
        with path.open('ab') as output:
            while block := self.proc.stderr.read(CHUNK):
                output.write(block); output.flush()

    def keepalive(self):
        # A receive callback must NEVER wait on the shared stdin writer lock.
        # One dedicated thread (not one per heartbeat) may wait under transport
        # backpressure while receive continues draining SSH/master stdout.
        while not self.error and self.proc is not None and self.proc.poll() is None:
            try:
                write_frame(self.proc.stdin, self.write_lock, b'H', 0)
            except (OSError, ValueError):
                return
            time.sleep(1)

    def receive(self, nonce, sha):
        try:
            line = self.proc.stdout.readline(8193)
            if not line.startswith(b'FORE_PIPE_AGENT ') or len(line) > 8192:
                raise ValueError('Unexpected SSH stdout before agent handshake')
            hello = json.loads(line[len(b'FORE_PIPE_AGENT '):])
            if (hello.get('protocol') != PROTOCOL or hello.get('nonce') != nonce
                    or hello.get('implementation') != sha or hello.get('host') != self.config['expected_host']):
                raise ValueError('Agent identity/nonce/protocol mismatch')
            with self.lock:
                self.hello = hello
                self.record('CONNECTED', hello=hello)
                self.ready.set()
            while True:
                kind, ident, data = read_frame(self.proc.stdout)
                if kind == b'H':
                    continue
                if kind == b'A':
                    continue
                if kind == b'K':
                    with self.lock:
                        channel = self.pending.get(ident)
                    if channel:
                        channel.credit.release()
                    continue
                if kind not in (b'O', b'R', b'X'):
                    raise ValueError('Invalid agent response')
                with self.lock:
                    channel = self.pending.get(ident)
                    if kind == b'X':
                        rc = json.loads(data)['returncode']
                        self.counts['completed'] += 1
                        if rc:
                            self.counts['failed'] += 1
                        self.record('COMPLETE', request_id=ident, returncode=rc)
                if channel:
                    if kind == b'X':
                        channel.remote_done.set()
                        channel.credit.release()
                    channel.relay(kind, data)
        except Exception as error:
            self.fail(type(error).__name__ + ': ' + str(error))

    def command(self, stream, spec):
        self.start()
        with self.lock:
            if len(self.pending) >= 24:
                raise RuntimeError('Shared pipe command limit reached')
            self.ident += 1
            ident = self.ident
            channel = CommandChannel(self, ident, stream, spec.get('timeout_seconds'))
            self.pending[ident] = channel
            channel.start()
            purpose = spec.get('purpose', 'unclassified')
            self.counts[purpose] += 1
            self.record('COMMAND', request_id=ident, purpose=purpose,
                        command_sha256=hashlib.sha256(spec['command'].encode()).hexdigest())
        try:
            write_frame(self.proc.stdin, self.write_lock, b'Q', ident,
                        json.dumps(dict(command=spec['command'])).encode())
            while True:
                kind, _, data = read_frame(stream)
                if kind not in (b'I', b'F'):
                    raise ValueError('Invalid client stdin frame')
                if self.error:
                    return
                if channel.done.is_set():
                    return
                if channel.remote_done.is_set():
                    channel.done.wait()
                    return
                if kind == b'I':
                    while not channel.credit.acquire(timeout=.05):
                        if channel.done.is_set():
                            return
                        if channel.remote_done.is_set():
                            channel.done.wait()
                            return
                    if channel.done.is_set():
                        return
                    if channel.remote_done.is_set():
                        channel.done.wait()
                        return
                write_frame(self.proc.stdin, self.write_lock, kind, ident, data)
                if kind == b'F':
                    channel.eof_sent = True
                    # Keep handler/socket alive while receiver owns output.
                    while True:
                        if channel.done.wait(.02):
                            return
        except (OSError, EOFError):
            # Client timeout/exit closes ONLY its own command input. No SSH
            # child, shared master, training process or pool is signalled.
            pass
        finally:
            # EOF for a disconnected input stream is sent once, by a private
            # daemon. A broken/blocked transport cannot hold the endpoint lock.
            if not channel.eof_sent and not channel.remote_done.is_set():
                channel.eof_sent = True
                def close_input():
                    try:write_frame(self.proc.stdin, self.write_lock, b'F', ident)
                    except OSError:pass
                threading.Thread(target=close_input, daemon=True).start()
            channel.finish()


def serve(config_path):
    cfg = json.loads(Path(config_path).read_text())
    home = Path(cfg['state_dir']); home.mkdir(parents=True, exist_ok=True)
    guard = (home / 'broker.lock').open('a')
    fcntl.flock(guard, fcntl.LOCK_EX | fcntl.LOCK_NB)
    path = Path(cfg['socket'])
    if path.exists():
        raise RuntimeError('Pool socket exists; inspect owner rather than replace it')
    endpoints = {name: Endpoint(name, row, home) for name, row in cfg['endpoints'].items()}
    listener = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    listener.bind(str(path)); os.chmod(path, 0o600); listener.listen(32)
    atomic(home / 'broker.json', dict(pid=os.getpid(), socket=str(path), config=str(config_path), automatic_reconnect=False))

    def handle(connection):
        stream = connection.makefile('rwb', buffering=0)
        try:
            uid = struct.unpack('3i', connection.getsockopt(socket.SOL_SOCKET, socket.SO_PEERCRED, 12))[1]
            if uid != os.getuid():
                raise PermissionError('Pool peer uid differs')
            kind, _, data = read_frame(stream)
            if kind != b'Q':
                raise ValueError('Expected request')
            spec = json.loads(data)
            if spec.get('action') == 'status':
                result = dict(host=socket.gethostname(), pid=os.getpid(),
                              endpoints={k: v.stats() for k, v in endpoints.items()})
                write_frame(stream, threading.Lock(), b'O', 0, json.dumps(result).encode())
                write_frame(stream, threading.Lock(), b'X', 0, b'{"returncode":0}')
            else:
                endpoints[spec['endpoint']].command(stream, spec)
        except Exception as error:
            try:
                write_frame(stream, threading.Lock(), b'R', 0, (type(error).__name__ + ': ' + str(error) + '\n').encode())
                write_frame(stream, threading.Lock(), b'X', 0, b'{"returncode":255}')
            except OSError:
                pass
        finally:
            stream.close(); connection.close()

    try:
        while True:
            connection, _ = listener.accept()
            threading.Thread(target=handle, args=(connection,), daemon=True).start()
    finally:
        listener.close(); path.unlink(missing_ok=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', required=True)
    serve(parser.parse_args().config)
