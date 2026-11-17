from closed_common import *
import fcntl,importlib.util,socket,subprocess,sys,time
sys.path.insert(0,str(E/'eval'));import eae_launch
s=importlib.util.spec_from_file_location('leases',E/'eval/coverage_20261109/controller.py');pool=importlib.util.module_from_spec(s);s.loader.exec_module(pool)
def run():
 root=W/'nodes'/socket.gethostname();root.mkdir(parents=True,exist_ok=True)
 with (root/'pilot.lock').open('a') as lock:
  fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB);running={};todo=list(TASKS);born=time.monotonic()
  while todo or running:
   for task,(p,handles,log) in list(running.items()):
    if p.poll() is not None:
     atomic(root/(task+'.EXIT.json'),dict(code=p.returncode,utc=now()));log.close()
     for x in handles:x.close()
     del running[task]
   for g in pool.c.gpu_snapshot()['idle_gpu_indices'] if todo and pool.admission.allow_new_work() else []:
    try:handles=pool.gpu_locks(g)
    except BlockingIOError:continue
    task=todo.pop(0);log=(root/(task+'.pilot.log')).open('a')
    env=eae_launch.sim_environment(eae_launch.clean_environment(),g)
    p=subprocess.Popen([str(eae_launch.SIM),'-B','-u',str(H/'expert.py'),'--task',task,'--limit','1'],cwd=E,env=env,stdout=log,stderr=subprocess.STDOUT,stdin=subprocess.DEVNULL,pass_fds=tuple(x.fileno() for x in handles))
    running[task]=(p,handles,log);atomic(root/(task+'.STARTED.json'),dict(pid=p.pid,gpu=g,host=socket.gethostname(),utc=now()))
    if not todo:break
   atomic(root/'PILOT_STATUS.json',dict(utc=now(),pid=os.getpid(),running={t:p.pid for t,(p,_,_) in running.items()},pending=todo))
   if time.monotonic()-born>7200 and not running:break
   time.sleep(10)
if __name__=='__main__':run()
