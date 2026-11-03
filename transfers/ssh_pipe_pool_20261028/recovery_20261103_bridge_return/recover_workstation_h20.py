#!/usr/bin/python3
"""Once-only workstation pool replacement, reusing authenticated SSH masters."""
from pathlib import Path
import datetime
import hashlib
import json
import os
import shutil
import subprocess
import time

root = Path.home() / 'workspace/fore/relay/g4_chunked_20261026/ssh_pipe_pool_20261028'
home = root / 'recovery_20261103_h20_return'
runtime = root / 'candidate_backpressure_20261030'
old_config_bytes = (root/'config.json').read_bytes()
cfg = json.loads(old_config_bytes)
old = subprocess.run([str(Path.home()/'.local/bin/fore-remote'), '--status'],
                     capture_output=True, text=True, timeout=5, check=True)
old_status = json.loads(old.stdout)
if any(e['active'] for e in old_status['endpoints'].values()):
    raise RuntimeError('An old lane is active; replacement not attempted')
if old_status['endpoints']['h20-4']['status'] != 'MANUAL_RECOVERY_REQUIRED':
    raise RuntimeError('H20-4 status changed; replacement not attempted')
if not Path(cfg['endpoints']['h20-4']['socket']).is_socket():
    raise RuntimeError('Authenticated H20-4 master socket missing')
for e in cfg['endpoints'].values():
    if not all(x in e['ssh'] for x in ('ProxyCommand=/bin/false', 'ControlMaster=no',
                                      'BatchMode=yes', 'ConnectionAttempts=1',
                                      'PasswordAuthentication=no',
                                      'KbdInteractiveAuthentication=no')):
        raise RuntimeError('Endpoint does not enforce authenticated-master reuse')
expected = {
 'pool.py': 'fca754beeac1039fa987fc2542e7b20a7f7dcd1f1e8c03737f5ca060d409aac7',
 'agent.py': 'd18f82613579840bcb55b3c7b11d2bb4f37ab6ebd04ce687cb3a3c3e229cb42c',
 'client.py': '60a1ebbaf42babf93c4a5b74c85abca5fa32bb6a6138712a75c7aead21288c50',
}
for name, digest in expected.items():
    if hashlib.sha256((runtime/name).read_bytes()).hexdigest() != digest:
        raise RuntimeError('Runtime differs: '+name)
home.mkdir(exist_ok=False)
shutil.copy2(__file__, home/'recover_workstation_h20.py') if __file__ != '<stdin>' else None
(home/'config.previous.json').write_bytes(old_config_bytes)
(home/'old.status.json').write_text(json.dumps(old_status, indent=2)+'\n')
cfg.update(socket='/tmp/fore-pipe-pc-1001-credit-return-20261103.sock',
           state_dir=str(home/'state'))
config_path = home/'config.credit.json'
config_path.write_text(json.dumps(cfg, indent=2)+'\n')
receipt = dict(utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
               state='ATTEMPT_ONCE', automatic_retry=False, signals_sent=False,
               new_authentication_allowed=False, public_config_switched=False)
(home/'ATTEMPT.json').write_text(json.dumps(receipt, indent=2)+'\n')
def save():
    (home/'DEPLOYMENT.json').write_text(json.dumps(receipt, indent=2)+'\n')
try:
    with (home/'broker.log').open('xb') as out:
        p = subprocess.Popen(['/usr/bin/python3', '-u', '-B', str(runtime/'pool.py'),
                              '--config', str(config_path)], stdin=subprocess.DEVNULL,
                             stdout=out, stderr=subprocess.STDOUT, start_new_session=True)
    receipt['broker_pid'] = p.pid
    save()
    for _ in range(100):
        if Path(cfg['socket']).is_socket():
            break
        if p.poll() is not None:
            raise RuntimeError('New broker stopped before listening')
        time.sleep(.05)
    if not Path(cfg['socket']).is_socket():
        raise RuntimeError('New broker socket missing')
    start = time.monotonic()
    env = dict(os.environ, FORE_PIPE_CONFIG=str(config_path), PYTHONDONTWRITEBYTECODE='1')
    test = subprocess.run(['/usr/bin/python3','-B',str(root/'client.py'), 'h20-4',
                           '--purpose','status','--command','hostname'],
                          stdin=subprocess.DEVNULL, capture_output=True,text=True,
                          env=env, timeout=20)
    receipt['h20_4_hostname'] = dict(returncode=test.returncode,stdout=test.stdout,
                                    stderr=test.stderr,seconds=time.monotonic()-start)
    if test.returncode or test.stdout.strip() != cfg['endpoints']['h20-4']['expected_host']:
        raise RuntimeError('H20-4 one attempt failed; no retry')
    if (root/'config.json').read_bytes() != old_config_bytes:
        raise RuntimeError('Public config changed during warmup; no overwrite')
    tmp = root/'config.h20-return-20261103.tmp'
    with tmp.open('x') as f:
        json.dump(cfg,f,indent=2)
        f.write('\n')
    os.replace(tmp,root/'config.json')
    receipt.update(state='ACTIVE_NEW_WORKSTATION_POOL',public_config_switched=True,
                   switched_utc=datetime.datetime.now(datetime.timezone.utc).isoformat())
    save()
    print(json.dumps(receipt,indent=2))
except Exception as error:
    receipt.update(state='FAILED_NO_RETRY',error=repr(error))
    save()
    print(json.dumps(receipt,indent=2))
    raise SystemExit(1)
