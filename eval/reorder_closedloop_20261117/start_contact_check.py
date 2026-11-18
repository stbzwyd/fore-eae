from reorder_common import *
import sys,importlib.util,subprocess
sys.path.insert(0,str(E/'eval'));import eae_launch
s=importlib.util.spec_from_file_location('pool',E/'eval/coverage_20261109/controller.py');pool=importlib.util.module_from_spec(s);s.loader.exec_module(pool)
for gpu in pool.c.gpu_snapshot()['idle_gpu_indices']:
 try:handles=pool.gpu_locks(gpu)
 except BlockingIOError:continue
 fds=tuple(x.fileno() for x in handles);env=eae_launch.sim_environment(dict(eae_launch.clean_environment(),CRAFT_LOCK_FDS=','.join(map(str,fds))),gpu)
 with (W/'CONTACT_SIM_CHECK.log').open('a') as log:
  p=subprocess.Popen([str(eae_launch.SIM),'-B','-u',str(H/'check_contacts_sim.py')],cwd=E,env=env,stdout=log,stderr=subprocess.STDOUT,stdin=subprocess.DEVNULL,pass_fds=fds,start_new_session=True)
 atomic(W/'CONTACT_SIM_CHECK.started.json',dict(pid=p.pid,gpu=gpu,utc=now()));print('STARTED',p.pid,gpu);break
else:raise RuntimeError('No idle GPU')
