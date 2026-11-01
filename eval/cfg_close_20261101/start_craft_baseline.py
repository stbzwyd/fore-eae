"""Seed the already-authorized CRAFT dev baseline before its checkpoint arrives."""
import fcntl
import hashlib
import json
from pathlib import Path
import socket
import time

ROOT=Path(__file__).resolve().parents[2]

def main():
    assert socket.gethostname()=='dsw-256313-7c5577578f-l44qk'
    d=ROOT/'eval/craft_h20_20261101'
    assert json.loads((d/'IMPORT_ACCEPTANCE.json').read_text())['status']=='PASS'
    with (d/'registration.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        p=d/'REGISTRY.json';r=json.loads(p.read_text())
        if r['jobs']:
            assert any(j['model_group']=='fm42' for j in r['jobs'])
            print('Baseline already registered; no duplicate');return
        before=p.read_bytes();templates=json.loads((d/'TEMPLATES.json').read_text())
        for kind,rep in [('e0',0),('e0',1),('e1',0)]:
            job=dict(templates[kind]);name=f'craftdev_20261101_fm42_{kind}_r{rep}'
            job.update(name=name,case='fm42',model_group='fm42',replicate=rep,
                out=str(ROOT/'eval/results'/name),batch_id=r['batch_id'],
                panel='dev_odd' if kind=='e0' else 'screen2',
                episodes=list(range(1,20,2)) if kind=='e0' else list(range(20,40)),
                schedule_priority=[0 if kind=='e0' else 1,len(r['jobs']),rep],
                wait_original_drop15=False,port_base=63300+10*len(r['jobs']))
            r['jobs'].append(job)
        # No checkpoint received is asserted; later handoff adds only CRAFT jobs.
        assert r['received']==[] and not r['sealed']
        stamp=time.time_ns();archive=d/f'BASELINE_ADMISSION_{stamp}.json'
        archive.write_text(json.dumps(dict(before=json.loads(before),after=r,
            template_sha256=hashlib.sha256((d/'TEMPLATES.json').read_bytes()).hexdigest(),
            reason='Authorized CRAFT matched dev baseline, start on newly idle H20 cards'),indent=2)+'\n')
        q=p.with_name(p.name+'.tmp');q.write_text(json.dumps(r,indent=2)+'\n');q.replace(p)
    print(json.dumps(dict(status='REGISTERED',jobs=[j['name'] for j in r['jobs']],receipt=str(archive))))

if __name__=='__main__':main()
