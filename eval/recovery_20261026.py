"""Authorized recovery queues; reuse the frozen E0/E1 worker and protocol.

Each controller owns one fixed, disjoint GPU set. New checkpoint promotion is
separate and must supply a full SHA verification receipt. No training entrypoint.
"""
import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

import g4_eval_h20 as legacy

ROOT = Path(__file__).resolve().parent.parent


class Recovery(legacy.Factory):
    def __init__(self, args, jobs):
        self.gpus = args.gpus
        self.jobs = jobs
        self.shared = args.state_dir.parent / 'job_claims'
        self.shared.mkdir(parents=True, exist_ok=True)
        self.gpu_locks = []
        for gpu in self.gpus:
            lock = (args.state_dir.parent / ('gpu' + str(gpu) + '.lock')).open('a')
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            self.gpu_locks.append(lock)
        super().__init__(args)

    def wait_gpus(self):
        while True:
            r = subprocess.run(['nvidia-smi', '--query-gpu=index,uuid,memory.used',
                                '--format=csv,noheader,nounits'], capture_output=True, text=True,
                               check=True, timeout=15)
            rows = [line.split(',') for line in r.stdout.splitlines() if line.strip()]
            selected = {uuid.strip() for index, uuid, mem in rows if int(index) in self.gpus}
            occupied = {int(index): int(mem) for index, uuid, mem in rows
                        if int(index) in self.gpus and int(mem) > 32}
            if len(selected) != len(self.gpus):
                raise legacy.Review('Assigned GPU set is incomplete')
            apps = legacy.gpu_processes()
            active = [row for row in apps if row['gpu_uuid'] in selected]
            if not active and not occupied:
                return
            self.write('waiting_assigned_gpu_idle', gpu_processes=active, memory_mb=occupied)
            time.sleep(20)

    def stage(self, key, command, check, **kwargs):
        prior = self.args.state_dir / (legacy.slug(key) + '.json')
        record = legacy.read(prior) if prior.is_file() else {}
        if record.get('state') == 'running':
            pid, ticks = record.get('child_pid'), record.get('child_start_ticks')
            while pid and legacy.process_start(pid) == ticks:
                try:
                    stat = Path('/proc/' + str(pid) + '/stat').read_text().rsplit(')', 1)[1].split()
                    argv = [v.decode() for v in Path('/proc/' + str(pid) + '/cmdline').read_bytes().split(b'\0') if v]
                except (FileNotFoundError, ProcessLookupError):
                    break
                if stat[0] in ('Z', 'X'):
                    break
                if argv != list(map(str, record.get('command', []))):
                    raise legacy.Review('Cannot adopt changed child identity')
                self.active = {k: record.get(k) for k in
                               ('stage', 'command', 'log', 'started_utc', 'child_pid', 'child_start_ticks')}
                self.write('adopting_verified_running_child')
                time.sleep(15)
            self.active = None
        # The original stage validates complete artifacts before adopting them.
        # An incomplete dead attempt is preserved and recorded FAILED, never duplicated.
        return super().stage(key, command, check, **kwargs)

    def checkpoint_ready(self, job):
        checkpoint = Path(job['checkpoint'])
        if not (checkpoint / 'params').is_dir() or not (checkpoint / 'assets').is_dir():
            return False
        if job.get('baseline_spec'):
            spec = legacy.read(Path(job['baseline_spec']))
            if Path(spec['checkpoint']).resolve() != checkpoint.resolve():
                raise legacy.Review('Baseline source checkpoint differs')
            summary = legacy.read(Path(job['baseline_spec']).with_name('summary.json'))
            if summary.get('complete') is not True or summary.get('episodes') != 160:
                raise legacy.Review('Baseline is not an existing complete 160-scene run')
            return True
        marker = ROOT / 'validation/recovery_20261026/checkpoints' / (job['exp'] + '.json')
        if not marker.is_file():
            return False
        proof = legacy.read(marker)
        if proof.get('status') != 'PASS' or proof.get('verified') is not True:
            raise legacy.Review('Checkpoint promotion proof is not verified')
        if proof.get('exp') != job['exp'] or not proof.get('files'):
            raise legacy.Review('Checkpoint identity or file inventory is missing')
        manifest = Path(proof['manifest_path'])
        if legacy.digest(manifest) != proof.get('manifest_sha256'):
            raise legacy.Review('Checkpoint manifest SHA differs')
        source = legacy.read(manifest)
        expected = {row['path']: row for row in source['files']}
        paths = [row['path'] for row in proof['files']]
        if (source.get('exp') != job['exp'] or len(expected) != len(source['files'])
                or len(set(paths)) != len(paths) or set(paths) != set(expected)
                or proof.get('files_verified') != len(paths)
                or not any(p.startswith('params/') for p in paths)
                or not any(p.startswith('assets/') for p in paths)):
            raise legacy.Review('Checkpoint complete manifest inventory differs')
        if Path(proof['checkpoint_dir']).resolve() != checkpoint.resolve():
            raise legacy.Review('Checkpoint promotion path differs')
        for row in proof['files']:
            relative = Path(row['path'])
            if relative.is_absolute() or '..' in relative.parts or row['sha256'] != expected[row['path']]['sha256'] or row['size'] != expected[row['path']]['size']:
                raise legacy.Review('Checkpoint file identity differs')
            p = checkpoint / row['path']
            st = p.stat()
            # Full SHA was checked during promotion. Reject post-promotion mutation.
            if st.st_size != row['size'] or st.st_mtime_ns != row['mtime_ns']:
                raise legacy.Review('Checkpoint mutated after SHA verification: ' + str(p))
        return True

    def job(self, job):
        name = job['name']
        checkpoint = job['checkpoint']
        kind = job['kind']
        rep = job.get('replicate', 0)
        output = ROOT / 'eval/results' / name
        command = [legacy.JAX, ROOT/'eval/g4_eval_h20.py', '--launch-eval', '--name', name,
                   '--checkpoint', checkpoint, '--variant', 'check', '--arm',
                   'step' if kind == 'e0' else 'fixed', '--execute', '25',
                   '--replicate', str(rep), '--tasks', '@dev_8.txt', '--episodes', '0-19',
                   '--gpus', ','.join(map(str, self.gpus)), '--sims-per-gpu', '2',
                   '--port-base', str(self.args.port_base), '--max-retries', '3']
        if kind == 'e0':
            command.extend(['--expert-source', ROOT/'eval/results/e0_b0_dev8'])
        self.stage(name, command,
                   lambda: legacy.eval_complete(name, kind, checkpoint, rep),
                   outputs=[output], gpu=True,
                   env={'G4_LOG_HOOK_DIR': str(self.hook_dir),
                        'G4_EVAL_LOG_DIR': str(output/'logs/runtime')})
        if kind == 'e0':
            report = output/'report.json'
            self.stage(name+'_report', [legacy.SIM, ROOT/'eval/step_e0_report.py',
                       '--name', name, '--json', report],
                       lambda: legacy.e0_report_complete(report, name), outputs=[report],
                       log_override=output/'report.txt')
            for baseline, tag in [('e0h20_s3ctrl_dev8', 'ctrl'), ('e0h20_s3v2_dev8', 'v2')]:
                self.v11([baseline, name], 'recovery_' + job['exp'] + '_vs_' + tag)

    def run(self):
        while True:
            done = 0
            for job in self.jobs:
                claim = self.shared / (job['name'] + '.json')
                previous = legacy.read(claim) if claim.is_file() else {}
                if previous.get('status') in ('COMPLETE', 'FAILED'):
                    done += 1
                    continue
                try:
                    if not self.checkpoint_ready(job):
                        continue
                    legacy.atomic(claim, {'status': 'RUNNING', 'pid': os.getpid(),
                                         'utc': legacy.now(), 'job': job})
                    self.job(job)
                    legacy.atomic(claim, {'status': 'COMPLETE', 'utc': legacy.now(), 'job': job})
                    done += 1
                except (legacy.Pending, legacy.Review, subprocess.SubprocessError,
                        ValueError, KeyError, OSError) as error:
                    legacy.atomic(claim, {'status': 'FAILED', 'utc': legacy.now(),
                                         'job': job, 'error': str(error)})
                    self.errors[job['name']] = str(error)
                    done += 1
            self.write('queue_complete' if done == len(self.jobs) else 'waiting_checkpoint',
                       pending=len(self.jobs)-done, queue=[j['name'] for j in self.jobs])
            time.sleep(20)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--jobs', required=True, type=Path)
    p.add_argument('--state-dir', required=True, type=Path)
    p.add_argument('--gpus', required=True)
    p.add_argument('--port-base', required=True, type=int)
    p.add_argument('--plan', action='store_true')
    a = p.parse_args()
    a.gpus = [int(s) for s in a.gpus.split(',')]
    a.status = a.state_dir/'heartbeat.json'
    a.poll_seconds = 20
    jobs = json.loads(a.jobs.read_text())
    if len({j['name'] for j in jobs}) != len(jobs) or len(set(a.gpus)) != len(a.gpus):
        p.error('duplicate jobs or GPUs')
    if any(j['kind'] not in ('e0', 'e1') or j.get('replicate', 0) not in (0, 1) for j in jobs):
        p.error('only registered E0/E1 rep0/rep1 are allowed')
    if a.plan:
        print(json.dumps({'jobs': jobs, 'gpus': a.gpus, 'port_base': a.port_base}, indent=2))
        return
    a.state_dir.parent.mkdir(parents=True, exist_ok=True)
    Recovery(a, jobs).run()


if __name__ == '__main__':
    main()
