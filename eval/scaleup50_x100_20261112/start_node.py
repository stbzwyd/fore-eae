"""Root invokes after whitelist and release; no GPU process is hidden here."""
import importlib.util
import json
import subprocess
from pathlib import Path

H = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location('hist100_controller', H / 'controller.py')
m = importlib.util.module_from_spec(spec)
spec.loader.exec_module(m)


def main():
    assert m.guard.released(), 'Root release and CPU check required before supervisor'
    assert m.b.HOST in ('a100-1', 'a100-2', 'a100-3')
    node = m.b.N
    node.mkdir(parents=True, exist_ok=True)
    owner = m.c.read(node / 'SUPERVISOR_START.json').get('owner', {})
    if m.c.alive(owner):
        print(json.dumps(dict(status='ALREADY_RUNNING', owner=owner)))
        return
    with (node / 'supervisor.log').open('a') as log:
        child = subprocess.Popen(['/usr/bin/python3', '-B', '-u', str(H / 'controller.py'), '--supervise'],
            stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT, start_new_session=True, cwd=m.E)
    receipt = dict(owner=m.c.identity(child.pid), utc=m.c.utc(), host=m.b.HOST)
    m.c.atomic(node / 'SUPERVISOR_START.json', receipt)
    print(json.dumps(receipt))


if __name__ == '__main__':
    main()
