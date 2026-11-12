"""Lightweight frozen protocol, allocation and asset checks; no GPU work."""
import ast
import hashlib
import json
from pathlib import Path
import sys
from datetime import datetime, timezone
import register as r
import launch_job


def main():
    m = r.read(r.W / 'MANIFEST.json')
    ready = r.read(m['scene_ready'])
    templates = r.read(r.E / 'validation/closed_loop_20261110/descriptors/closed1110_B0__core160_r0.json')
    assert len(m['jobs']) == 40
    seen = set()
    routes = {}
    for j in m['jobs']:
        d = r.read(j['descriptor'])
        assert d['tasks'] == [j['task']] and d['episodes'] == list(range(40, 100))
        assert d['replicate'] == 0 and d['guidance_scale'] == 1 and d['execute'] == 25
        for key in ('scene_panel', 'task_config', 'observe_inputs', 'kind'):
            assert d[key] == templates[key], (key, j['name'])
        assert 'step_limit' not in d, 'Keep actual per-task core limit'
        assert j['assigned_host'] == r.TASK_HOST[j['task']]
        assert d['batch_id'] == 'core_mainrest480_20261112'
        cp = Path(j['checkpoint'])
        assert (cp / 'params/_METADATA').is_file() and (cp / '_CHECKPOINT_METADATA').is_file() and (cp / 'assets').is_dir()
        panel = Path(d['scene_panel']) / (j['task'] + '.json')
        assert r.sha(panel) == ready['source_sha256'][str(panel)]
        assert len(r.read(panel)['accepted']) == 100
        assert Path(d['out']).name == j['name'] and Path(d['out']).is_relative_to(r.W)
        assert Path(j['command'][0]).is_file()
        for ep in d['episodes']:
            key = (j['model'], j['task'], ep)
            assert key not in seen
            seen.add(key)
        source, args = launch_job.plan(d, 0)
        assert source.is_file()
        routes[j['model']] = dict(launcher=str(source), interface=d['interface'], service=d['service'], variant=d['variant'])
    assert len(seen) == 2400
    for f in r.H.glob('*.py'):
        ast.parse(f.read_text(), filename=str(f))
    sources = [r.E / 'eval/eae_launch.py', r.E / 'eval/eae_run.py',
               r.E / 'eval/hard_pool_20261105/launch.py', r.E / 'eval/coverage_20261109/launch_job.py',
               r.E / 'training/coverage_20261109/serve_coverage.py', r.E / 'training/scaleup_20261104/serve_scale.py']
    receipt = dict(status='PASS', utc=datetime.now(timezone.utc).isoformat(),
                   jobs=40, episodes=2400, unique_scenes=480, cpu_only=True,
                   models=routes, source_sha256={str(p): r.sha(p) for p in sources},
                   checks=['unique 2400 model/scenes', 'exact frozen main_rest SHA',
                           'same task fixed host across all five models', 'checkpoint assets ready',
                           'core original worker/noise/scene text/task limits', 'effective B0 base config',
                           'physical existing Python', 'new modules syntax'])
    (r.W / 'CPU_CHECK.json').write_text(json.dumps(receipt, indent=2) + '\n')
    print(json.dumps(receipt))


if __name__ == '__main__':
    main()
