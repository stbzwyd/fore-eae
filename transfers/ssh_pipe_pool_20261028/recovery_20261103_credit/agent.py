"""Persistent SSH stdio command server. Only its bootstrap creates SSH."""
import json
import os
import queue
import socket
import struct
import subprocess
import sys
import threading
import time

HEADER = struct.Struct('!cII')
LIMIT = 1024 * 1024
CHUNK = 65536
PROTOCOL = 'fore_shared_ssh_pipe_v2_credit'


def exact(stream, size):
    data = bytearray()
    while len(data) < size:
        part = stream.read(size - len(data))
        if not part:
            raise EOFError('pipe closed')
        data.extend(part)
    return bytes(data)


def read_frame(stream):
    kind, ident, size = HEADER.unpack(exact(stream, HEADER.size))
    if size > LIMIT:
        raise ValueError('frame too large')
    return kind, ident, exact(stream, size)


def write_frame(stream, lock, kind, ident, data=b''):
    if len(data) > LIMIT:
        raise ValueError('frame too large')
    with lock:
        packet = memoryview(HEADER.pack(kind, ident, len(data)) + data)
        while packet:
            size = stream.write(packet)
            if not size:
                raise BrokenPipeError('short frame write')
            packet = packet[size:]
        stream.flush()


def agent_main(nonce, implementation):
    inp, out = sys.stdin.buffer, sys.stdout.buffer
    lock = threading.Lock()
    jobs, jobs_lock = {}, threading.Lock()
    stopped = threading.Event()

    def send(kind, ident, data=b''):
        if not stopped.is_set():
            try:
                write_frame(out, lock, kind, ident, data)
            except (BrokenPipeError, OSError):
                stopped.set()

    def heartbeats():
        # The preserved legacy reverse bridge carries a five-second socket
        # timeout from create_connection(). Keep that transport active without
        # reopening SSH, until its worker can be replaced at a safe boundary.
        while not stopped.wait(1):
            send(b'H', 0)

    def execute(ident, command, inputs):
        process = None
        try:
            process = subprocess.Popen(['/bin/sh', '-c', command], stdin=subprocess.PIPE,
                                       stdout=subprocess.PIPE, stderr=subprocess.PIPE, bufsize=0)
            send(b'A', ident)

            def input_pump():
                try:
                    while True:
                        block = inputs.get()
                        if block is None:
                            break
                        view = memoryview(block)
                        while view:
                            written = process.stdin.write(view)
                            if not written:
                                raise BrokenPipeError()
                            view = view[written:]
                        # One consumed stdin frame restores one per-command
                        # credit. The global frame reader never waits on it.
                        send(b'K', ident)
                except (OSError, ValueError):
                    # A command may exit without consuming stdin. Drain its
                    # bounded queue until EOF so it cannot stall other jobs.
                    if block is not None:
                        send(b'K', ident)
                    while inputs.get() is not None:
                        send(b'K', ident)
                finally:
                    try:
                        process.stdin.close()
                    except OSError:
                        pass

            def output_pump(stream, kind):
                try:
                    while block := stream.read(CHUNK):
                        send(kind, ident, block)
                finally:
                    stream.close()

            threading.Thread(target=input_pump, daemon=True).start()
            threads = [threading.Thread(target=output_pump, args=(process.stdout, b'O'), daemon=True),
                       threading.Thread(target=output_pump, args=(process.stderr, b'R'), daemon=True)]
            for thread in threads:
                thread.start()
            rc = process.wait()
            for thread in threads:
                thread.join()
            send(b'X', ident, json.dumps(dict(returncode=rc)).encode())
        except Exception as error:
            send(b'R', ident, (type(error).__name__ + ': ' + str(error)).encode())
            send(b'X', ident, b'{"returncode":127}')
        finally:
            with jobs_lock:
                jobs.pop(ident, None)

    hello = dict(protocol=PROTOCOL, nonce=nonce, implementation=implementation,
                 host=socket.gethostname(), pid=os.getpid(), uid=os.getuid())
    out.write(('FORE_PIPE_AGENT ' + json.dumps(hello) + '\n').encode()); out.flush()
    threading.Thread(target=heartbeats, daemon=True).start()
    try:
        while not stopped.is_set():
            kind, ident, data = read_frame(inp)
            if kind == b'H':
                continue
            if kind == b'Q':
                spec = json.loads(data)
                command = spec['command']
                if not isinstance(command, str) or not command or len(command) > 262144:
                    raise ValueError('invalid command')
                with jobs_lock:
                    if ident in jobs or len(jobs) >= 32:
                        send(b'R', ident, b'Agent active command limit; this request rejected\n')
                        send(b'X', ident, b'{"returncode":255}')
                        continue
                    # Popen/execute may not have consumed ANY input yet. Reserve
                    # a separate17th slot forEOF after all16 credited I frames.
                    inputs = queue.Queue(maxsize=17)
                    jobs[ident] = inputs
                threading.Thread(target=execute, args=(ident, command, inputs), daemon=True).start()
            elif kind in (b'I', b'F'):
                with jobs_lock:
                    inputs = jobs.get(ident)
                # Child exit can race the caller's final stdin EOF.
                if inputs is not None:
                    # The paired broker allows only16 unacknowledged I frames;
                    # and a dedicated17th queue slot always fits its EOF.
                    # Never block all commands on one child's stdin consumer.
                    try:
                        inputs.put_nowait(data if kind == b'I' else None)
                    except queue.Full:
                        # Protocol mismatch cannot silently discard weight data.
                        # Stop this transport explicitly rather than return0.
                        raise ValueError('stdin credit violation; refusing truncation')
            else:
                raise ValueError('invalid frame kind')
    except (EOFError, BrokenPipeError, OSError):
        pass
    finally:
        stopped.set()
        # Never signal an existing GPU worker or process group. On lost input,
        # owned commands see stdin EOF; detached deployments remain independent.
        with jobs_lock:
            for inputs in jobs.values():
                try:
                    inputs.put_nowait(None)
                except queue.Full:
                    pass


if __name__ == '__main__':
    agent_main(sys.argv[1], sys.argv[2])
