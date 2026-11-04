"""Reload our recorded CPU node/components only; detached GPU workers survive."""
import argparse,json,subprocess,shlex
from pathlib import Path
p=argparse.ArgumentParser();p.add_argument('host',choices=['h20-3','h20-4']);a=p.parse_args()
code="""import json,os,signal,time,subprocess
from pathlib import Path
key=%r
r=Path('/data/yandong_claude_xfer/fore_eae/validation/gpu_pool_20261104/nodes')/key
c=json.loads((r/'CURRENT.json').read_text());rows=[c['owner']]+[v['owner'] for v in c['components'].values() if v.get('owner')]
(r/('CPU_RELOAD_'+str(time.time_ns())+'.json')).write_text(json.dumps(c,indent=2))
for v in rows:
 p=Path('/proc',str(v['pid']))
 if not p.exists():continue
 f=(p/'stat').read_text().rsplit(')',1)[1].split();args=(p/'cmdline').read_bytes().decode().split('\\0')
 assert int(f[19])==v['start_ticks'] and any(x.endswith('/h20_dispatch.py') for x in args) and key in args
 os.kill(v['pid'],signal.SIGTERM)
time.sleep(1)
subprocess.run(['/usr/bin/python3','-B','/data/yandong.wang/workspace/fore/v2/runs/20261020_eae/eval/gpu_pool_20261104/host_control.py','--ensure'],check=True)
"""%a.host
r=subprocess.run(['/home/yandong.wang/.local/bin/fore-remote',a.host,'--purpose','deploy','--command',shlex.join(['/home/yandong.wang/a100ns.sh','/usr/bin/python3','-c',code])],capture_output=True,text=True,timeout=40)
if r.returncode:print(r.stdout,r.stderr);raise SystemExit(r.returncode)
j=json.loads(r.stdout);print(json.dumps(dict(host=a.host,ensure=j['ensure'])))
