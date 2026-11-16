"""Reload only this newly created CPU queue; GPU workers untouched."""
import os,signal,time,subprocess
from pathlib import Path
import json
H=Path(__file__).resolve().parent;E=H.parents[1];W=E/'validation/sibling_swap_probe_20261116'
def read(p):return json.loads(p.read_text()) if p.exists() else {}
import sys
sys.path.insert(0,str(E/'eval/gpu_pool_20261104'))
import common as c
n=W/'nodes'/c.host_key()
for f in ['SUPERVISOR_START.json','CURRENT.json']:
 owner=read(n/f).get('owner',{})
 if c.alive(owner):
  pid=owner['pid'];cmd=open(f'/proc/{pid}/cmdline','rb').read().decode(errors='replace')
  assert str(H/'controller.py') in cmd
  os.kill(pid,signal.SIGTERM)
time.sleep(1)
subprocess.run(['/usr/bin/python3','-B',str(H/'start_node.py')],check=True)
