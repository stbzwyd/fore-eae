"""Repeat bn only; historical B0/plain scores retained as old-noise references."""
from datetime import datetime,timezone
from protocol import W,E,read,atomic

def collect():
 m=read(W/'ACTIVE_MANIFEST.json');sel=read(W/'SELECTION.json');rows=[];states={};errors=[]
 lines=['# execute50退化任务：仅双路补一轮','',f'更新UTC：{datetime.now(timezone.utc).isoformat()}','用户最新要求只复测双路。B0与普通引用之前相同100场景的已有eval；两者未补跑。双路使用新推理噪声rep1，因此“新双路−旧普通”是跨噪声参考，不标成同噪声配对结果。原双路分数保留，不择优替换。','','| 任务 | 历史B0/100 | 历史普通/100 | 原双路/100 | 新双路成功/已完成 | 满100后新双路−旧普通 |','|---|---:|---:|---:|---:|---:|']
 for j in m['jobs']:
  task=j['task'];s=read(j['summary']);n=s.get('episodes',0);score=s.get('successes',0);t=read(W/'jobs'/j['name']/'TERMINAL.json');states[j['name']]=t.get('status','NOT_TERMINAL')
  if t.get('status')=='FAILED':errors.append(dict(job=j['name'],terminal=t))
  orig=next(r for r in sel['original_rows'] if r['task']==task);old=[orig['models'][k]['successes'] for k in ('B0','expanded_plain','expanded_bn')];delta=score-old[1] if n==100 else None
  rows.append(dict(task=task,old_B0=old[0],old_plain=old[1],old_bn=old[2],new_bn_successes=score,new_bn_completed=n,cross_noise_delta_pp=delta))
  lines.append('| '+' | '.join([task,*map(str,old),f'{score}/{n}',f'{delta:+d}pp' if delta is not None else '待满100'])+' |')
 terminal=all(s in ('COMPLETE','FAILED','PAUSED_BY_USER') for s in states.values());d=dict(utc=datetime.now(timezone.utc).isoformat(),complete=all(s=='COMPLETE' for s in states.values()),terminal=terminal,rows=rows,states=states,errors=errors,scope='BN only, old B0/plain reused, different inference noise');atomic(W/'REPORT.json',d)
 p=W/'REPORT.md.tmp';p.write_text('\n'.join(lines)+'\n');p.replace(W/'REPORT.md')
 if terminal and not (W/'FINAL_REPORT_READY.json').exists():
  atomic(W/'FINAL_REPORT_READY.json',dict(utc=d['utc'],complete=d['complete'],report=str(W/'REPORT.md')))
  with (E/'docs/G4_PROGRESS.md').open('a') as f:f.write('\n\nexecute50下降任务仅双路一轮复测已到终态，见validation/hist50_decline_repeat_20261113/REPORT.md；历史B0/plain复用，不自动追加。\n')
 return d
if __name__=='__main__':collect()
