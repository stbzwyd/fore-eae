from pathlib import Path
import importlib.util,sys,types
p=Path.home()/'workspace/fore/relay/relay_copy.py'
spec=importlib.util.spec_from_file_location('existing_sha_relay_tar_fetch',p);m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);native=m.ssh
def ssh(host,command,*args,**kwargs):
 if command=='command -v rsync || true':return types.SimpleNamespace(stdout=b'')
 return native(host,command,*args,**kwargs)
m.ssh=ssh;m.main()
