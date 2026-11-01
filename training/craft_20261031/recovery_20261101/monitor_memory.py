"""Read-only two-second GPU sampling for the owned smoke process."""
import datetime
import json
from pathlib import Path
import subprocess
import time
HERE=Path(__file__).resolve().parent
JOB=HERE.parent/'runtime/jobs/smoke20_mem1'

def main():
    start=json.loads((JOB/'STARTED.json').read_text())
    trainer=json.loads((JOB/'TRAINER_PID.json').read_text())
    gpu=start['gpus'][0];pid=trainer['pid']
    record=Path('/proc',str(pid),'stat').read_text().rsplit(')',1)[1].split()[19]
    peak=0;samples=0
    with (JOB/'MEMORY_SAMPLES.jsonl').open('x') as log:
        while True:
            try:
                stat=Path('/proc',str(pid),'stat').read_text().rsplit(')',1)[1].split()
                alive=stat[19]==record and stat[0]!='Z'
            except FileNotFoundError:alive=False
            if not alive or (JOB/'EXIT.json').exists():break
            row=subprocess.check_output(['nvidia-smi','-i',str(gpu),
                '--query-gpu=memory.used,utilization.gpu','--format=csv,noheader,nounits'],text=True,timeout=10)
            memory,util=[int(x.strip()) for x in row.strip().split(',')]
            peak=max(peak,memory);samples+=1
            now=datetime.datetime.now(datetime.timezone.utc).isoformat()
            log.write(json.dumps(dict(utc=now,memory_MiB=memory,utilization=util))+'\n');log.flush()
            p=JOB/'MEMORY_MAX.pending.json'
            p.write_text(json.dumps(dict(status='SAMPLING',gpu=gpu,peak_MiB=peak,samples=samples,
                sample_interval_s=2,utc=now),indent=2));p.replace(JOB/'MEMORY_MAX.json')
            time.sleep(2)
    out=JOB/'MEMORY_MAX.pending.json'
    out.write_text(json.dumps(dict(status='FINISHED',gpu=gpu,peak_MiB=peak,samples=samples,
        sample_interval_s=2,note='Observed sampled peak, not an allocation trace.',
        utc=datetime.datetime.now(datetime.timezone.utc).isoformat()),indent=2))
    out.replace(JOB/'MEMORY_MAX.json')

if __name__=='__main__':main()
