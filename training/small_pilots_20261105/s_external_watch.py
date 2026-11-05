"""Publish only actual A100-2 S completion to the existing H20 arm queue."""
import fcntl
import json
from pathlib import Path
import shlex
import subprocess
import time
import external_assignment as external

HERE=Path(__file__).resolve().parent
WORK=HERE/'runtime_a100/arms/s'
REMOTE=Path('/data/yandong.wang/workspace/fore/h20_shared_20261104/training/small_pilots_20261105/runtime_h20')


def main():
    WORK.mkdir(parents=True,exist_ok=True)
    with (WORK/'completion_bridge.lock').open('a') as guard:
        fcntl.flock(guard,fcntl.LOCK_EX|fcntl.LOCK_NB)
        for _ in range(4*24*60):
            result=external.read(WORK/'OUTBOUND_EXTERNAL_RESULT.json')
            if not result:
                time.sleep(60);continue
            assert result['source_host']=='a100-2' and result['arm']=='s'
            assert result['status']==result['source_terminal']['status']
            script="import pathlib,json,sys;sys.path.insert(0,"+repr(str(HERE))+ ");import external_assignment as e;w=pathlib.Path("+repr(str(REMOTE))+ ");v=json.loads("+repr(json.dumps(result))+ ");assert e.assignment(w,'s').get('assigned_host')=='a100-2';e.atomic(w/'external_results/s.json',v);e.sync_results(w,{'s':'sep2x2_20261105_seponly_s42'});print(v['status'])"
            for retry in range(4):
                p=subprocess.run(['/home/yandong.wang/.local/bin/fore-remote','h20-4','--purpose','deploy',
                    '--command',shlex.join(['python3','-c',script])],capture_output=True,text=True,timeout=90)
                if p.returncode==0:
                    external.atomic(WORK/'COMPLETION_PUBLISHED.json',dict(source=result,remote=p.stdout));return
                external.atomic(WORK/f'bridge_error{retry}.json',dict(stderr=p.stderr[-1500:],source=result))
                time.sleep(60)
            return
        external.atomic(WORK/'BRIDGE_DEADLINE.json',dict(status='FINITE_96H_LIMIT'))


if __name__=='__main__':main()
