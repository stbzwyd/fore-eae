"""Deploy the user's experiment freeze to the existing shared H20 checkout."""
import hashlib
import io
import json
import shlex
import subprocess
import tarfile
from pathlib import Path

E = Path(__file__).resolve().parents[2]
O = E / 'validation/experiment_freeze_20261111'
FILES = [
    'eval/experiment_freeze_20261111/experiment_policy.py',
    'eval/experiment_freeze_20261111/FREEZE.json',
    'training/coverage_20261109/worker.py',
    'training/nocf_20261110/worker.py',
]


def main():
    expected = {p: hashlib.sha256((E / p).read_bytes()).hexdigest() for p in FILES}
    payload = io.BytesIO()
    with tarfile.open(fileobj=payload, mode='w:gz') as tar:
        for p in FILES:
            tar.add(E / p, arcname=p, recursive=False)
    program = '''import sys,io,tarfile,pathlib,hashlib,json,os
E=pathlib.Path(ROOT);expected=HASHES
assert str(E.resolve()).startswith('/data/yandong.wang/'), str(E.resolve())
with tarfile.open(fileobj=io.BytesIO(sys.stdin.buffer.read()),mode='r:gz') as tar:
 for m in tar:
  assert m.isfile() and m.name in expected
  data=tar.extractfile(m).read();assert hashlib.sha256(data).hexdigest()==expected[m.name]
  p=E/m.name;p.parent.mkdir(parents=True,exist_ok=True)
  tmp=p.with_name(p.name+'.freeze.'+str(os.getpid()));tmp.write_bytes(data);tmp.replace(p)
sys.path.insert(0,str(E/'eval/experiment_freeze_20261111'))
import experiment_policy as p
assert p.active()
assert not p.allows({'name':'unregistered_new_training','model':'new'})
try:p.training_guard()
except SystemExit as ex:assert ex.code==0
else:raise AssertionError('training guard did not stop')
print(json.dumps(dict(status='H20_SHARED_FREEZE_DEPLOYED',physical_root=str(E.resolve()),sha256=expected,gpu_signals=0)))
'''.replace('ROOT', repr(str(E))).replace('HASHES', repr(expected))
    p = subprocess.run([
        '/home/yandong.wang/.local/bin/fore-remote', 'h20-4', '--purpose', 'deploy',
        '--command', shlex.join(['python3', '-c', program]),
    ], input=payload.getvalue(), capture_output=True, timeout=90)
    O.mkdir(parents=True, exist_ok=True)
    (O / 'H20_DEPLOY_STDOUT.txt').write_bytes(p.stdout)
    (O / 'H20_DEPLOY_STDERR.txt').write_bytes(p.stderr)
    p.check_returncode()
    responses = [json.loads(x) for x in p.stdout.decode().splitlines() if x.startswith('{')]
    assert any(r.get('status') == 'H20_SHARED_FREEZE_DEPLOYED' for r in responses)
    r = dict(status='APPLIED', files=expected, responses=responses,
             authentication='existing_fore_remote_only', gpu_signals=0)
    (O / 'H20_DEPLOYED.json').write_text(json.dumps(r, indent=2) + '\n')
    print(json.dumps(r))


if __name__ == '__main__':
    main()
