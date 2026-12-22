"""Finite benchmark-controller repair, after the current owned episode closes."""
from pathlib import Path
import json,os,signal,subprocess,sys,time,datetime,traceback
HERE=Path(__file__).resolve().parent;E=HERE.parents[1];OLD=E/'validation/variant_task_20261029';NEW=E/'validation/variant_task_20261029_r3';sys.path.insert(0,str(E/'eval'))
from g4_keeper import identity,same_process,signal_exact,atomic

def now():return datetime.datetime.now(datetime.timezone.utc).isoformat()
def finish_owned(pin,first):
 if same_process(pin,identity(pin['pid'])):signal_exact(pin,first)
 deadline=time.monotonic()+20
 while same_process(pin,identity(pin['pid'])) and time.monotonic()<deadline:time.sleep(.25)
 if same_process(pin,identity(pin['pid'])):signal_exact(pin,signal.SIGKILL)

def main():
 NEW.mkdir(parents=True,exist_ok=True);b=json.loads((OLD/'R3_BOUNDARY_PREPARATION.json').read_text());target=Path(b['closed_result'])
 assert b['action']=='PAUSE_CPU_ONLY_WAIT_CURRENT_EPISODE_RESULT'
 while not target.exists():
  if not same_process(b['worker'],identity(b['worker']['pid'])):break
  atomic(NEW/'handoff_state.json',dict(phase='WAIT_CURRENT_OWN_EPISODE_BOUNDARY',utc=now(),pid=os.getpid(),case=b['case'],result=str(target),worker=b['worker']));time.sleep(.5)
 # A closed result is preserved before interrupting a possible next setup; no active measured episode is reused.
 closed=json.loads(target.read_text()) if target.exists() else None
 c=identity(b['controller']['pid']);assert same_process(b['controller'],c) and c['state']=='T'
 finish_owned(b['supervisor'],signal.SIGTERM);finish_owned(b['worker'],signal.SIGINT)
 for server in b['servers']:finish_owned(server,signal.SIGTERM)
 signal_exact(b['controller'],signal.SIGKILL)
 atomic(NEW/'TECHNICAL_REPLACEMENT.json',dict(utc=now(),reason=b['reason'],old_run=str(OLD),old_controller=b['controller'],old_worker=b['worker'],closed_episode_result=str(target),closed_episode_preserved=closed is not None,new_results_never_resume_old_controller_results=True,threshold_rule='Actual gripper closure relative to initial open state plus real finger contact and attributed movement; no fitted absolute closed threshold',first_counterexample=str(OLD/'BOTTLE_ATTRIBUTION_DIAGNOSTIC.json')))
 command=[sys.executable,'-B','-u',str(HERE/'campaign_r3.py'),'--supervise','--gpu','0']
 with (NEW/'bootstrap.log').open('x') as log:child=subprocess.Popen(command,cwd=HERE,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
 atomic(NEW/'handoff_state.json',dict(phase='R3_SUPERVISOR_STARTED',utc=now(),pid=os.getpid(),new_child=identity(child.pid),command=command,old_originals_preserved=True))
if __name__=='__main__':
 try:main()
 except Exception:NEW.mkdir(parents=True,exist_ok=True);atomic(NEW/'handoff_state.json',dict(phase='FAILED',utc=now(),pid=os.getpid(),error=traceback.format_exc()));raise
