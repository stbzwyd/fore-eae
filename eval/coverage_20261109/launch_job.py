"""Route only the policy service; reuse unchanged held8 and core workers."""
import argparse
import hashlib
import importlib.util
import json
from pathlib import Path
import subprocess
import sys

HERE = Path(__file__).resolve().parent
E = HERE.parents[1]
SERVICE = E / 'training/coverage_20261109/serve_coverage.py'


def routed_command(argv, job):
    values = list(map(str, argv))
    is_server = any(Path(x).name == 'eae_serve.py' for x in values)
    is_server |= str(E / 'eval/hard_pool_20261105/serve.py') in values
    if not is_server:
        return values
    values = [str(SERVICE) if Path(x).name == 'eae_serve.py'
              or x == str(E / 'eval/hard_pool_20261105/serve.py') else x for x in values]
    if '--hard-service' in values:
        index = values.index('--hard-service')
        del values[index:index+2]
    if '--interface' not in values:
        values += ['--interface', job['interface']]
    values += ['--queries', str(job['query_count_for_service'])]
    return values


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--job', type=Path, required=True)
    p.add_argument('--gpu', type=int, required=True)
    p.add_argument('--plan', action='store_true')
    a = p.parse_args()
    job = json.loads(a.job.read_text())
    if job['coverage_group'] in ('C', 'D') and job['coverage_panel'] == 'held8':
        raise ValueError('C/D held8 locked: development evaluation only')
    held = job['coverage_panel'] == 'held8'
    source = E / ('validation/scaleup_20261104/launch_eval.py' if held else 'eval/hard_pool_20261105/launch.py')
    if a.plan:
        print(json.dumps(dict(source=str(source), service=str(SERVICE), job=str(a.job), gpu_started=False)))
        return
    spec = importlib.util.spec_from_file_location('coverage_frozen_eval', source)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    runtime_job = dict(job)
    if held:
        # The legacy dispatcher selects its scale path; subprocess routing below
        # replaces the service only, after that path has added --interface.
        runtime_job['service'] = 'scale'
    out = Path(job['out'])
    out.mkdir(parents=True, exist_ok=True)
    runtime_path = out / 'COVERAGE_EXECUTION_JOB.json'
    if runtime_path.exists():
        if json.loads(runtime_path.read_text()) != runtime_job:
            # A queue retry changes only its port/resume flag, never the model or panel.
            runtime_path = out / ('COVERAGE_EXECUTION_JOB_' + str(a.gpu) + '_' + str(job['port_base']) + '.json')
    if not runtime_path.exists():
        runtime_path.write_text(json.dumps(runtime_job, indent=2) + '\n')

    class Routing:
        def __getattr__(self, name):
            return getattr(subprocess, name)

        def Popen(self, argv, *args, **kwargs):
            routed = routed_command(argv, job)
            if routed != list(map(str, argv)):
                receipt = out / ('COVERAGE_SERVICE_' + str(job['port_base']) + '.json')
                if not receipt.exists():
                    receipt.write_text(json.dumps(dict(command=routed,
                        service_sha256=hashlib.sha256(SERVICE.read_bytes()).hexdigest(),
                        interface=job['interface'], queries=job['query_count_for_service']), indent=2) + '\n')
            return subprocess.Popen(routed, *args, **kwargs)

    module.subprocess = Routing()
    if held:
        sys.argv = [str(source), '--job', str(runtime_path), '--gpu', str(a.gpu)]
    else:
        sys.argv = [str(source), '--job', str(runtime_path), '--gpus', str(a.gpu), '--sims-per-gpu', '1']
    return module.main()


if __name__ == '__main__':
    main()
