from closed_common import *
import importlib.util,subprocess,sys
sys.path.insert(0,str(E/'eval'));import eae_launch
s=importlib.util.spec_from_file_location('leases',E/'eval/coverage_20261109/controller.py');pool=importlib.util.module_from_spec(s);s.loader.exec_module(pool)
for g in pool.c.gpu_snapshot()['idle_gpu_indices']:
 try:handles=pool.gpu_locks(g)
 except BlockingIOError:continue
 with (W/'boundary_debug.log').open('a') as log:
  p=subprocess.Popen([str(eae_launch.SIM),'-B','-u',str(H/'debug_boundary.py')],cwd=E,env=eae_launch.sim_environment(eae_launch.clean_environment(),g),stdout=log,stderr=subprocess.STDOUT,stdin=subprocess.DEVNULL,start_new_session=True,pass_fds=tuple(x.fileno() for x in handles))
 atomic(W/'DEBUG_STARTED.json',dict(utc=now(),pid=p.pid,gpu=g));print('DEBUG_STARTED',p.pid,g)
 for h in handles:h.close()
 break
else:print('NO_IDLE_GPU')
