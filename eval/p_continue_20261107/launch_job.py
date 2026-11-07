"""Reuse hard/E0 execution contracts; explicitly route P continuation server."""
from pathlib import Path
import importlib.util,subprocess
E=Path(__file__).resolve().parents[2];H=Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location('pnext_hard_eval',E/'eval/hard_pool_20261105/launch.py');m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
class Routing:
 def __getattr__(self,k):return getattr(subprocess,k)
 def Popen(self,argv,*args,**kw):
  argv=[str(H/'serve.py') if str(x)==str(m.HERE/'serve.py') else x for x in argv]
  return subprocess.Popen(argv,*args,**kw)
m.subprocess=Routing()
if __name__=='__main__':m.main()
