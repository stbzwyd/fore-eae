from reorder_common import *
import subprocess,time
receipt=read(W/'CONTACT_SIM_CHECK.started.json');pid=receipt['pid'];deadline=time.monotonic()+1800
while time.monotonic()<deadline:
 result=read(W/'CONTACT_SIM_CHECK.json')
 if result.get('status')=='PASS':
  for row in result['rows']:assert row['version']=='contact_entities_v2'
  stop=W/'STOP_REQUEST.json'
  if stop.exists():stop.rename(W/'STOP_REQUEST.contact_v1_archived.json')
  atomic(W/'STATUS.json',dict(utc=now(),status='STARTING_CONTACT_V2',contact_check=result['utc']))
  subprocess.run(['/usr/bin/python3','-B',str(H/'start.py')],check=True);break
 try:
  args=Path(f'/proc/{pid}/cmdline').read_bytes().split(b'\0')
  alive=str(H/'check_contacts_sim.py').encode() in args
 except FileNotFoundError:alive=False
 if not alive:
  atomic(W/'STATUS.json',dict(utc=now(),status='STOPPED_CONTACT_CHECK_FAILURE',pid=pid,log=str(W/'CONTACT_SIM_CHECK.log')));raise SystemExit(1)
 atomic(W/'STATUS.json',dict(utc=now(),status='WAIT_CONTACT_CHECK',pid=os.getpid(),check_pid=pid,results_retained=True));time.sleep(10)
else:
 atomic(W/'STATUS.json',dict(utc=now(),status='STOPPED_CONTACT_CHECK_TIMEOUT',pid=pid));raise SystemExit(1)
