"""Durable E5 evaluation queue: wait for idle GPUs, validate, run first/score/oracle, then report.

Run with the prescribed JAX Python under setsid nohup; no training is launched.
GPU occupancy is checked from nvidia-smi process lists, including graphics contexts.
Every result name is new; existing E0/E1 results and processes are never changed.
"""
import argparse
import fcntl
import json
import os
from pathlib import Path
import signal
import socket
import subprocess
import time
import traceback
import xml.etree.ElementTree as ET

from eae_launch import HERE, JAX, SIM, atomic, clean_environment, int_list
from step_artifacts import digest

RUN = HERE.parent
WORK = RUN/'implementation/e5_20261022'
CHECKPOINT = RUN/'checkpoints/pi05_aloha_full_base/checkQ_5k/5000'


def idle_gpus():
    root = ET.fromstring(subprocess.check_output(['nvidia-smi', '-q', '-x'], text=True))
    return [i for i, gpu in enumerate(root.findall('gpu')) if not gpu.findall('processes/process_info')]


def free_ports(ports):
    for port in ports:
        with socket.socket() as sock:
            if sock.connect_ex(('127.0.0.1', port)) == 0: return False
    return True


class Pipeline:
    def __init__(self, gpus):
        self.gpus, self.children = gpus, []
        self.env = clean_environment()
        (WORK/'logs').mkdir(parents=True, exist_ok=True)
        (WORK/'validation').mkdir(parents=True, exist_ok=True)

    def status(self, phase, **extra):
        value = dict(phase=phase, pid=os.getpid(), time=time.time(), **extra)
        atomic(WORK/'status.json', value)
        print(json.dumps(value), flush=True)

    def wait_idle(self, gpus, ports):
        while True:
            idle = idle_gpus()
            if set(gpus) <= set(idle) and free_ports(ports): return
            self.status('waiting_for_resources', required_gpus=gpus, idle_gpus=idle, ports=ports)
            time.sleep(30)

    def wait_existing(self, pids):
        """Wait for explicitly named EAE launchers before resuming their result directories."""
        pending = list(pids)
        while pending:
            running = []
            for pid in pending:
                proc = Path('/proc')/str(pid)
                try:
                    command = (proc/'cmdline').read_bytes().split(b'\0')
                    state = (proc/'stat').read_text().split(') ', 1)[1].split()[0]
                    if state == 'Z' or not any(command): continue
                    if proc.joinpath('cwd').resolve() != HERE or not any(Path(os.fsdecode(c)).name == 'eae_launch.py' for c in command if c):
                        raise RuntimeError(f'PID {pid} is not an EAE launcher in {HERE}; refusing to wait on a reused PID')
                    running.append(pid)
                except FileNotFoundError:
                    pass
            pending = running
            if pending:
                self.status('waiting_for_smoke', launcher_pids=pending, score_validation_passed=True)
                time.sleep(15)

    def spawn(self, label, command, env=None):
        with (WORK/'logs'/f'{label}.log').open('a') as log:
            log.write(f'\nE5 start {time.time():.3f}: {json.dumps(command)}\n'); log.flush()
            child = subprocess.Popen(command, cwd=HERE, env=env or self.env, stdin=subprocess.DEVNULL,
                                     stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
        child.e5_label = label
        self.last_stage = label
        self.children.append(child)
        self.status('running', label=label, child_pid=child.pid, command=command)
        return child

    def wait(self, children):
        def check_failed():
            failed = [c for c in children if c.poll() not in (None, 0)]
            if failed:
                detail = [{'stage': c.e5_label, 'pid': c.pid, 'exit_code': c.returncode,
                           'log': str(WORK/'logs'/f'{c.e5_label}.log')} for c in failed]
                raise RuntimeError(f'E5 stage failed: {json.dumps(detail)}')
        while any(c.poll() is None for c in children):
            check_failed()
            time.sleep(5)
        check_failed()

    def run(self, label, command, env=None):
        self.wait([self.spawn(label, command, env)])

    def launch(self, name, gpus, port, select, *, oracle=False, smoke=False):
        command = [str(JAX), '-B', '-u', str(HERE/'eae_launch.py'), '--name', name, '--checkpoint', str(CHECKPOINT),
                   '--variant', 'check_qlora', '--arm', 'step', '--conditions', 'arm,object' if oracle else 'step,arm,object',
                   '--candidates', '16' if oracle else '8', '--select', select, '--execute', '25',
                   '--tasks', 'blocks_ranking_size' if smoke else '@dev_8.txt', '--episodes', '1' if smoke else '0-9' if oracle else '0-19',
                   '--gpus', ','.join(map(str, gpus)), '--sims-per-gpu', '1' if smoke else '2' if oracle else '4',
                   '--port-base', str(port), '--max-retries', '2' if smoke else '30', '--expert-source',
                   str(HERE/'results'/('e5_first_n8' if oracle and not smoke else 'e0_b0_dev8'))]
        if oracle: command += ['--worker', 'step_oracle.py', '--max-steps', '1' if smoke else '3']
        return self.spawn(name, command)

    @staticmethod
    def require_complete(name):
        result = json.loads((HERE/'results'/name/'summary.json').read_text())
        if not result['complete']: raise RuntimeError(f'{name} incomplete: {result}')
        return result

    def validate_score(self):
        output = WORK/'validation/score.json'
        if output.exists() and json.loads(output.read_text()).get('passed'): return
        gpu = self.gpus[0]; port = 60200+gpu
        self.wait_idle([gpu], [port])
        ready = WORK/'validation/score_server_ready.json'
        ready.unlink(missing_ok=True)
        env = dict(self.env, CUDA_VISIBLE_DEVICES=str(gpu), JAX_PLATFORMS='cuda', XLA_PYTHON_CLIENT_PREALLOCATE='false')
        server = self.spawn('score_server', [str(JAX), '-B', '-u', str(HERE/'eae_serve.py'), '--checkpoint', str(CHECKPOINT),
                              '--variant', 'check_qlora', '--port', str(port), '--ready', str(ready)], env)
        try:
            started = time.monotonic()
            while not ready.exists():
                if server.poll() is not None: raise RuntimeError('score server exited')
                if time.monotonic()-started > 3600: raise TimeoutError('score server startup')
                time.sleep(5)
            self.run('score_validation', [str(JAX), '-B', '-u', str(RUN/'tests/t_e5_score.py'),
                                          '--port', str(port), '--out', str(output)], self.env)
        finally:
            self.stop_child(server)

    @staticmethod
    def stop_child(child):
        if child.poll() is None:
            # eae_launch catches SIGTERM and cleans up its separately sessioned children itself.
            child.send_signal(signal.SIGTERM)
            try: child.wait(timeout=45)
            except subprocess.TimeoutExpired:
                os.killpg(child.pid, signal.SIGKILL); child.wait()

    def execute(self):
        self.validate_score()
        gpu = self.gpus[0]
        for name, oracle, selection in [('e5_smoke_first_n8', False, 'first'), ('e5_smoke_score_n8', False, 'score'),
                                        ('e5_smoke_oracle_n16', True, 'score')]:
            summary = HERE/'results'/name/'summary.json'
            if summary.exists() and json.loads(summary.read_text()).get('complete'): continue
            self.wait_idle([gpu], [60300+gpu])
            self.wait([self.launch(name, [gpu], 60300, selection, oracle=oracle, smoke=True)])
            self.require_complete(name)
            result = json.loads((HERE/'results'/name/'blocks_ranking_size/episode001/result.json').read_text())
            if result.get('skipped') or not result['rollouts']: raise RuntimeError(f'{name} has no smoke rollouts')
        self.run('smoke_artifacts', [str(SIM), '-B', '-u', str(RUN/'tests/t_e5_artifacts.py'),
                                     '--out', str(WORK/'validation/smoke_artifacts.json')])
        split = max(1, len(self.gpus)//2)
        first_gpus, score_gpus = self.gpus[:split], self.gpus[split:]
        if not score_gpus: score_gpus = first_gpus
        self.wait_idle(self.gpus, [60000+g for g in first_gpus]+[60100+g for g in score_gpus])
        first = self.launch('e5_first_n8', first_gpus, 60000, 'first')
        if first_gpus == score_gpus:
            self.wait([first]); self.wait_idle(score_gpus, [60100+g for g in score_gpus])
        score = self.launch('e5_score_n8', score_gpus, 60100, 'score')
        self.wait([first, score])
        for name in ('e5_first_n8', 'e5_score_n8'): self.require_complete(name)
        self.wait_idle(self.gpus, [60400+g for g in self.gpus])
        self.wait([self.launch('e5_oracle_n16', self.gpus, 60400, 'score', oracle=True)])
        self.require_complete('e5_oracle_n16')
        self.run('report', [str(SIM), '-B', '-u', str(HERE/'step_bon_report.py'), '--out', str(WORK/'report.json')])
        self.status('complete', report=str(WORK/'report.json'))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--gpus', default='0-7')
    parser.add_argument('--wait-pids', default=None, help='wait for these existing EAE launcher PIDs before resuming')
    args = parser.parse_args()
    WORK.mkdir(parents=True, exist_ok=True)
    with (WORK/'pipeline.lock').open('w') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        sources = [HERE/p for p in ('eae_serve.py', 'eae_launch.py', 'step_eval.py', 'step_oracle.py',
                                    'step_artifacts.py', 'step_bon_report.py', 'e5_pipeline.py')]
        atomic(WORK/'source_receipt.json', {str(p.relative_to(RUN)): digest(p) for p in sources})
        pipeline = Pipeline(int_list(args.gpus))
        def stop(*_): raise InterruptedError('pipeline stopped')
        signal.signal(signal.SIGTERM, stop); signal.signal(signal.SIGINT, stop)
        try:
            if args.wait_pids: pipeline.wait_existing(int_list(args.wait_pids))
            pipeline.execute()
        except BaseException:
            pipeline.status('failed', failed_stage=getattr(pipeline, 'last_stage', None), error=traceback.format_exc())
            raise
        finally:
            for child in reversed(pipeline.children): pipeline.stop_child(child)


if __name__ == '__main__':
    main()
