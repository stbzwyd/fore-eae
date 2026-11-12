"""One read-only process/GPU snapshot, retained inside this evaluation batch."""
import json
import sys
from pathlib import Path
H = Path(__file__).resolve().parent
E = H.parents[1]
W = E / 'validation/core_mainrest480_20261112'
sys.path.insert(0, str(E / 'eval/gpu_pool_20261104'))
import common as c


def main():
    host = c.host_key()
    snapshot = c.gpu_snapshot()
    jobs = []
    for j in c.read(W / 'MANIFEST.json')['jobs']:
        for attempt in range(4):
            run = W / 'jobs' / j['name'] / f'attempt{attempt}'
            started = c.read(run / 'STARTED.json')
            if started.get('host') != host:
                continue
            out = Path(c.read(j['descriptor'])['out'])
            worker = c.read(out / 'worker0.json')
            jobs.append(dict(name=j['name'], gpu=started['gpu'], owner=started['owner'],
                             started_utc=started['utc'], owner_alive=c.alive(started['owner']),
                             exited=c.read(run / 'EXIT.json'),
                             server_ready=(out / 'server0_ready.json').exists(), worker=worker,
                             stage=worker.get('phase', 'MODEL_INITIALIZING').upper()))
    snapshot['jobs'] = jobs
    for card in snapshot['cards']:
        for app in card['compute_processes']:
            try:
                argv = Path('/proc', str(app['pid']), 'cmdline').read_bytes().decode().split('\0')
                app['belongs_to_this_batch'] = any('core_mainrest480_20261112' in x or 'coremainrest_' in x for x in argv)
                if app['belongs_to_this_batch']:
                    app['owner'] = c.identity(int(app['pid']))
            except OSError:
                app['belongs_to_this_batch'] = None
    path = W / 'nodes' / host / 'GPU_SNAPSHOT.json'
    c.atomic(path, snapshot)
    print(json.dumps(dict(host=host, utc=snapshot['utc'], path=str(path), started=len(jobs),
                          simulation_workers=sum(bool(j['worker']) for j in jobs),
                          evaluating=sum(j['worker'].get('phase') == 'evaluating' for j in jobs),
                          own_active_cards=[card['index'] for card in snapshot['cards'] if any(p.get('belongs_to_this_batch') for p in card['compute_processes'])])))


if __name__ == '__main__':
    main()
