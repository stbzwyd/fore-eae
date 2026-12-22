"""Use the closed_loop core routing without changing frozen evaluation code."""
import argparse
import json
from pathlib import Path
import runpy
import sys

E = Path(__file__).resolve().parents[2]


def plan(job, gpu):
    if job['model'] == 'B0':
        assert job['service'] == 'plain' and job['variant'] == 'base'
        source = E / 'eval/hard_pool_20261105/launch.py'
        args = ['--gpus', str(gpu), '--sims-per-gpu', '1']
    else:
        source = E / 'eval/coverage_20261109/launch_job.py'
        args = ['--gpu', str(gpu)]
    return source, args


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--job', type=Path, required=True)
    p.add_argument('--gpu', type=int, required=True)
    p.add_argument('--plan', action='store_true')
    a = p.parse_args()
    job = json.loads(a.job.read_text())
    assert job['episodes'] == list(range(100)) and job['replicate'] in (1, 2) and job['execute'] == 25
    source, args = plan(job, a.gpu)
    if a.plan:
        print(json.dumps(dict(source=str(source), arguments=args, variant=job['variant'], gpu_started=False)))
        return
    sys.path.insert(0, str(source.parent))
    sys.argv = [str(source), '--job', str(a.job), *args]
    runpy.run_path(str(source), run_name='__main__')


if __name__ == '__main__':
    main()
