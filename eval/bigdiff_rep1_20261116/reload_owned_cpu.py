"""Reload only exact new CPU controller PIDs; never workers/policy/sim."""
from pathlib import Path
import os,signal,time,subprocess,argparse,json
p=argparse.ArgumentParser();p.add_argument('--area',choices=['bigdiff_rep1_20261116','sibling_swap_probe_20261116'],required=True);a=p.parse_args()
E=Path(__file__).resolve().parents[2];H=E/'eval'/a.area;target=str(H/'controller.py');found=[]
for path in Path('/proc').iterdir():
 if not path.name.isdigit():continue
 try:argv=(path/'cmdline').read_bytes().decode().split('\0')
 except (OSError,UnicodeError):continue
 if target in argv and ('--run' in argv or '--supervise' in argv):found.append((int(path.name),argv))
for pid,argv in found:
 try:
  if (Path('/proc')/str(pid)/'cmdline').read_bytes().decode().split('\0')==argv:os.kill(pid,signal.SIGTERM)
 except ProcessLookupError:pass
print(json.dumps({'stopped_cpu_controllers':[p for p,_ in found],'workers_untouched':True}))
time.sleep(2)
subprocess.run(['/usr/bin/python3','-B',str(H/'start_node.py')],check=True)
