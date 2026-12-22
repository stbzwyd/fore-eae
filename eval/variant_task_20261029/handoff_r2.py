"""One finite CPU handoff at the naturally completed expert-worker boundary."""
from pathlib import Path
import json,os,signal,subprocess,sys,time,datetime,traceback
HERE=Path(__file__).resolve().parent;E=HERE.parents[1];D=E/'validation/variant_task_20261029';sys.path.insert(0,str(E/'eval'))
from g4_keeper import identity,same_process,signal_exact,atomic

def now():return datetime.datetime.now(datetime.timezone.utc).isoformat()
def main():
 boundary=json.loads((D/'R2_BOUNDARY_PREPARATION.json').read_text());controller=boundary['controller'];expert=boundary['child'];supervisor=json.loads((D/'supervisor_state.json').read_text());oldsuper=identity(supervisor['pid'])
 assert boundary['action']=='PAUSED_OWN_CPU_CONTROLLER_PRESERVE_EXPERT_CHILD_AND_GPU_LOCK'
 assert oldsuper and str(HERE/'campaign.py') in oldsuper['argv'] and '--supervise' in oldsuper['argv']
 while same_process(expert,identity(expert['pid'])):
  atomic(D/'handoff_r2_state.json',dict(phase='WAIT_OWN_EXPERT_NATURAL_EXIT',utc=now(),pid=os.getpid(),expert=expert,controller=controller));time.sleep(5)
 current=identity(controller['pid']);assert same_process(controller,current) and current['state']=='T','CPU controller identity/state changed'
 # The sole known child may be an unreaped zombie; never stop a live simulation or model server.
 for process in Path('/proc').iterdir():
  if not process.name.isdigit():continue
  try:fields=(process/'stat').read_text().rsplit(')',1)[1].split();ppid=int(fields[1])
  except (OSError,ValueError):continue
  if ppid==controller['pid']:assert fields[0] in ('Z','X'),('Unexpected live child at handoff',process.name)
 archive=D/'handoff_r2_archive';archive.mkdir(exist_ok=True)
 for name in ['supervisor_state.json','campaign_state.json','SOURCE_RELEASE.json']:
  p=D/name
  if p.exists():(archive/name).write_bytes(p.read_bytes())
 signal_exact(oldsuper,signal.SIGTERM);signal_exact(controller,signal.SIGKILL)
 command=[sys.executable,'-B','-u',str(HERE/'campaign_r2.py'),'--supervise','--gpu','0']
 with (D/'bootstrap_r2.log').open('x') as log:child=subprocess.Popen(command,cwd=HERE,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
 atomic(D/'handoff_r2_state.json',dict(phase='R2_SUPERVISOR_STARTED',utc=now(),pid=os.getpid(),new_child=identity(child.pid),command=command,expert_preserved_to_natural_exit=True,old_cpu_controller=controller,old_supervisor=oldsuper))
if __name__=='__main__':
 try:main()
 except Exception:atomic(D/'handoff_r2_state.json',dict(phase='FAILED',utc=now(),pid=os.getpid(),error=traceback.format_exc()));raise
