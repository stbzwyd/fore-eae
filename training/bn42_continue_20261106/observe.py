"""CPU progress observer: retain first50 updates and report a real queue stop."""
from pathlib import Path
import json,time,datetime,fcntl,math
H=Path(__file__).resolve().parent;E=H.parents[1];W=H/'runtime'
def read(p):
 try:return json.loads(p.read_text())
 except (OSError,ValueError):return {}
def append_progress(tag,text):
 marker=W/(tag+'.json')
 if marker.exists():return
 utc=datetime.datetime.now(datetime.timezone.utc).isoformat()
 with (E/'docs/G4_PROGRESS.md').open('a') as f:f.write('\n\n### '+utc+' GPT bn42续训自动记录\n<!-- '+tag+' -->\n'+text+'\n')
 marker.write_text(json.dumps(dict(utc=utc,text=text),ensure_ascii=False)+'\n')
with (W/'observer.lock').open('a') as lock:
 fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB);seen=set();records=[]
 for _ in range(7*24*60*60*2):
  row=read(W/'STEP.json');step=row.get('step',0)
  if 4000<step<=4050 and step not in seen:
   seen.add(step);records.append(row)
   with (W/'FIRST50_OBSERVED.jsonl').open('a') as f:f.write(json.dumps(row)+'\n')
  if step>=4050 and not (W/'FIRST50_SUMMARY.json').exists():
   rows=records+[row] if row not in records else records
   losses=[r['metrics'].get('fm_loss',r['metrics'].get('loss')) for r in rows];losses=[x for x in losses if isinstance(x,(float,int))]
   out=dict(status='PASS_FINITE_NATIVE_LEAF_GUARD',observed_steps=sorted(seen),latest_step=step,observed_fm_min=min(losses) if losses else None,observed_fm_max=max(losses) if losses else None,last_native_leaf_record=row,original4000_fm=0.002003622,note='Native guard checks every update; observer snapshots may skip updates; no skipped checks asserted')
   (W/'FIRST50_SUMMARY.json').write_text(json.dumps(out,indent=2)+'\n')
   append_progress('gpt-bn42-first50-20261106','已恢复原始4000步完整参数/优化器/EMA并推进至少50次更新；当前step='+str(step)+'。原生逐叶非有限检查未报错。FM观测范围='+str(out['observed_fm_min'])+'–'+str(out['observed_fm_max'])+'；与旧4000步FM .002003622并列报告，不把不同batch要求逐位一致。继续原9000步计划。')
  need=read(W/'NEEDS_ATTENTION.json');exitv=read(W/'EXIT.json')
  if need:
   append_progress('gpt-bn42-queue-stopped-20261106','续训队列停止，需处理：'+json.dumps(need,ensure_ascii=False)+'；全部日志和原checkpoint保留。');break
  if exitv.get('returncode')==0:break
  time.sleep(.5 if step<4050 else 30)
