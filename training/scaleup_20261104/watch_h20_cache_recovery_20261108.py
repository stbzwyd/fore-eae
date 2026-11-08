from pathlib import Path
import json,subprocess,time,datetime
H=Path(__file__).resolve().parent
W=Path('/data/yandong.wang/workspace/fore/h20_shared_20261104/validation/scaleup_recovery_20261108')
for i in range(180):
 p=H/'runtime/arms/fm/CURRENT.json'
 d=json.loads(p.read_text()) if p.exists() else {}
 if d.get('phase')=='FAILED':
  r=subprocess.run(['python3','-B',str(H/'recover_h20_arrow_cache_20261108.py')])
  (W/'CACHE_RETRY_WATCH.json').write_text(json.dumps(dict(status='RESTARTED' if r.returncode==0 else 'NEEDS_ATTENTION',returncode=r.returncode,utc=datetime.datetime.now(datetime.timezone.utc).isoformat()),indent=2)+'\n')
  break
 time.sleep(5)
else:
 (W/'CACHE_RETRY_WATCH.json').write_text(json.dumps(dict(status='NEEDS_ATTENTION',reason='previous builder did not terminate in15min'),indent=2)+'\n')
