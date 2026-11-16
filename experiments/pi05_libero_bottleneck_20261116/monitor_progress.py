"""Read existing trainer stdout; never changes the running trainer."""
import datetime,json,os,re
from pathlib import Path
H=Path(__file__).resolve().parent

def refresh():
 state=json.loads((H/'STATUS.json').read_text());phase=state.get('phase')
 if phase not in ('smoke50','train30000'):return {}
 path=H/(phase+'.log')
 if not path.exists():return {}
 with path.open('rb') as f:
  f.seek(max(0,path.stat().st_size-131072));text=f.read().decode(errors='replace')
 steps=list(re.finditer(r'Step (\d+): ([^\r\n]+)',text));bars=list(re.finditer(r'Progress on: (\d+)it/',text))
 if not steps and not bars:return {}
 last=steps[-1] if steps else None
 metrics={k:float(v) for k,v in re.findall(r'(\w+)=([-+\d.eE]+|nan|inf)',last[2])} if last else {}
 count=max(int(last[1])+1 if last else 0,int(bars[-1][1]) if bars else 0)
 rates=re.findall(r'rate:([\d.]+)s/it',text)
 out=dict(step=count,metrics=metrics,metrics_step=int(last[1]) if last else None,smoke=phase=='smoke50',phase=phase,seconds_per_step=float(rates[-1]) if rates else None,utc=datetime.datetime.fromtimestamp(path.stat().st_mtime,datetime.timezone.utc).isoformat(),source='Parsed existing trainer pbar/stdout; no trainer restart')
 p=H/f'STEP.{os.getpid()}.tmp';p.write_text(json.dumps(out));p.replace(H/'STEP.json');return out
if __name__=='__main__':print(json.dumps(refresh()))
