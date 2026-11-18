from closed_common import *
import collections,random
from analyze_trace import analyze

def ci(groups):
 if not groups or any(not g for g in groups):return None
 rng=random.Random(171117);values=[]
 for _ in range(2000):values.append(100*sum(sum(rng.choices(g,k=len(g)))/len(g) for g in groups)/len(groups))
 values.sort();return [values[49],values[1949]]

def collect():
 rows=[];outcomes={};candidates=[]
 for t in TASKS:
  for m in MODELS:
   for condition in ['taskcmd','stepcmd']:
    root=W/'runs'/m/t/condition/'episodes'/t
    data={int(p.parent.name[7:]):read(p) for p in root.glob('episode*/result.json') if read(p).get('complete')};outcomes[t,m,condition]=data
    hist=collections.Counter(r['max_k'] for r in data.values() if not r['success'])
    rows.append(dict(task=t,model=m,condition=condition,completed=len(data),success=sum(r['success'] for r in data.values()),expected=50,mean_policy_calls=sum(len(r.get('calls',[])) for r in data.values())/len(data) if data else None,failed_max_k=dict(hist)))
    if condition=='stepcmd':
     for ep,r in sorted(data.items()):
      if not r['success']:candidates.append(dict(relation_check=analyze(root/f'episode{ep:03d}'/'step_state_trace.json',t),task=t,model=m,episode=ep,max_k=r['max_k'],video=str(root/f'episode{ep:03d}'/'evaluation.mp4'),trace=str(root/f'episode{ep:03d}'/'step_state_trace.json'),manual_review='PENDING'))
 comparisons=[];interactions=[]
 for t in TASKS:
  for c in ['taskcmd','stepcmd']:
   p=outcomes[t,'expanded_plain',c];b=outcomes[t,'expanded_bn',c];shared=sorted(p.keys()&b.keys());delta=[int(b[e]['success'])-int(p[e]['success']) for e in shared]
   comparisons.append(dict(task=t,condition=c,paired=len(shared),delta_pp=100*sum(delta)/len(delta) if delta else None,ci95=ci([delta]) if len(delta)==50 else None))
  if t!='click_bell':
   groups=[outcomes[t,m,c] for m,c in [('expanded_bn','stepcmd'),('expanded_plain','stepcmd'),('expanded_bn','taskcmd'),('expanded_plain','taskcmd')]]
   eps=set.intersection(*(set(g) for g in groups));delta=[int(groups[0][e]['success'])-int(groups[1][e]['success'])-int(groups[2][e]['success'])+int(groups[3][e]['success']) for e in sorted(eps)]
   interactions.append(dict(task=t,n=len(delta),values=delta))
 all_interaction=all(g['n']==50 for g in interactions)
 d=dict(validity_notes=read(W/'INVALID_STEPCMD_PANELS.json'),utc=now(),comparison_scope='Primary: bn versus plain within immediate-replan stepcmd; stepcmd/taskcmd frequency differs, difference is not a pure command effect',runner_gates={m+'__'+t:{str(n):read(W/'runs'/m/t/f'RUNNER_GATE_{n}.json') for n in (20,50)} for m in MODELS if m!='B0' for t in TASKS},status=read(W/'STATUS.json'),completed=sum(r['completed'] for r in rows),expected=1500,rows=rows,comparisons=comparisons,interaction=dict(interpretation='Exploratory joint scheduling-and-command effect, not pure command or uniquely planning',complete=all_interaction,delta_pp=100*sum(sum(g['values'])/50 for g in interactions)/4 if all_interaction else None,ci95=ci([g['values'] for g in interactions]) if all_interaction else None),stalled_video_review_first10=candidates[:10],failed_relation_checks=candidates,expert_gates={t:read(W/'experts'/t/'VALIDATION_LATCH.json') for t in TASKS})
 atomic(W/'REPORT.json',d)
 lines=['# 分步命令闭环当前结果','',f"更新 {d['utc']}；完成 {d['completed']}/1500。尚未完成的不是失败。",'', '注意：按铃stepcmd受4cm提前切换伪影影响，不能作模型能力结论；积木stepcmd含切换/命令歧义。瓶子未受已发现的按铃/接触统计错误影响，但差距不能直接定位为空间表征损伤。','主比较为stepcmd内部双路−普通；stepcmd即时重规划、taskcmd固定50动作，跨条件差不作为纯命令效应。','', '|任务|模型|条件|成功/已完成|计划|平均调用次数|','|---|---|---|---:|---:|---:|']
 for r in rows:lines.append(f"|{r['task']}|{r['model']}|{r['condition']}|{r['success']}/{r['completed']}|50|{r['mean_policy_calls']}|")
 (E/'docs/STEPCMD_CLOSEDLOOP_RESULTS_20261117.md').write_text('\n'.join(lines)+'\n')
 return d
if __name__=='__main__':collect()
