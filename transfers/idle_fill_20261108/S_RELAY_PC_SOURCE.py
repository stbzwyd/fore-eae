from pathlib import Path
import subprocess,json,datetime,fcntl,shlex
H=Path.home()/'workspace/fore/relay/idle_fill_s_20261108';H.mkdir(exist_ok=True,parents=True)
g=(H/'relay.lock').open('a+');fcntl.flock(g,fcntl.LOCK_EX|fcntl.LOCK_NB)
def put(d):
 p=H/'CURRENT.json';t=p.with_suffix('.partial');t.write_text(json.dumps(d)+'\n');t.replace(p)
put(dict(status='COPYING_S_PARAMS_ASSETS',utc=datetime.datetime.now(datetime.timezone.utc).isoformat()))
with (H/'relay.log').open('a') as log:
 r=subprocess.run([str(Path.home()/'.local/bin/fore-run'),'--','python3',str(Path.home()/'workspace/fore/relay/relay_copy.py'),'a100:/data/yandong.wang/workspace/fore/v2/runs/20261020_eae/checkpoints/pi05_aloha_full_base/sep2x2_20261105_seponly_s42/4000','h20-3:/data/yandong.wang/workspace/fore/h20_shared_20261104/checkpoints/pi05_aloha_full_base/sep2x2_20261105_seponly_s42/4000','--batch-gb','0.5','--exclude','train_state/*'],stdout=log,stderr=subprocess.STDOUT)
if r.returncode:put(dict(status='FAILED',returncode=r.returncode));raise SystemExit(r.returncode)
launch='from pathlib import Path;import os,subprocess,json;E=Path("/data/yandong.wang/workspace/fore/v2/runs/20261020_eae");W=Path("/data/yandong.wang/workspace/fore/h20_shared_20261104/validation/idle_fill_20261108/h20_2");p=E/"eval/idle_fill_20261108/h20_controller.py";q=subprocess.Popen(["python3","-B","-u",str(p),"--supervise"],env=dict(os.environ,IDLE_FILL_COHORT="h20_2"),stdin=subprocess.DEVNULL,stdout=(W/"supervisor_start.log").open("a"),stderr=subprocess.STDOUT,start_new_session=True);print(json.dumps(dict(supervisor=q.pid)))'
r=subprocess.run([str(Path.home()/'.local/bin/fore-remote'),'h20-2','--purpose','deploy','--command',shlex.join(['python3','-c',launch])],capture_output=True,text=True)
put(dict(status='EVAL_STARTED'if r.returncode==0 else 'START_FAILED',returncode=r.returncode,stdout=r.stdout[-1000:],stderr=r.stderr[-1000:],utc=datetime.datetime.now(datetime.timezone.utc).isoformat()))
