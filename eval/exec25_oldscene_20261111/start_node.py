"""Start the diagnostic CPU supervisor, reusing existing authorized connections."""
import importlib.util,json,os,subprocess
from pathlib import Path
H=Path(__file__).resolve().parent;E=H.parents[1]
s=importlib.util.spec_from_file_location('exec25_controller',H/'controller.py');m=importlib.util.module_from_spec(s);s.loader.exec_module(m)
def main():
 n=m.b.N;n.mkdir(parents=True,exist_ok=True);old=m.c.read(n/'SUPERVISOR_START.json').get('owner',{})
 if m.c.alive(old):
  print(json.dumps(dict(status='ALREADY_RUNNING',owner=old,host=m.b.HOST)));return
 with (n/'supervisor.log').open('a') as log:
  child=subprocess.Popen(['/usr/bin/python3','-B','-u',str(H/'controller.py'),'--supervise'],stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,start_new_session=True,cwd=E)
 receipt=dict(owner=m.c.identity(child.pid),utc=m.c.utc(),host=m.b.HOST)
 m.c.atomic(n/'SUPERVISOR_START.json',receipt);print(json.dumps(receipt))
if __name__=='__main__':main()
