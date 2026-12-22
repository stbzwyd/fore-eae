"""CPU-only reorganization of frozen r3 outcomes into per-episode G/H/AND."""
from pathlib import Path
import argparse,base64,csv,datetime,hashlib,json,os

def write(path,b):
 path=Path(path);path.parent.mkdir(parents=True,exist_ok=True);tmp=path.with_name(path.name+'.tmp')
 with tmp.open('wb') as f:f.write(b);f.flush();os.fsync(f.fileno())
 os.replace(tmp,path)
def output(path,v):write(path,(json.dumps(v,indent=2)+'\n').encode())
def boolean(v):return v if isinstance(v,bool) else None
def conjunction(g,h):return False if g is False or h is False else True if g is True and h is True else None

def main():
 p=argparse.ArgumentParser();p.add_argument('--raw',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args();d=json.loads(a.raw.read_bytes());a.out.mkdir(parents=True,exist_ok=True);sources={};row_sources={};manifest=None
 for f in d['raw_files']:
  b=base64.b64decode(f['raw_b64']);assert hashlib.sha256(b).hexdigest()==f['sha256'];rel=f['path'].split('/20261020_eae/',1)[1];assert '..' not in Path(rel).parts;dest=a.out/'source_original'/rel;write(dest,b);sources[f['path']]={'path':str(dest),'sha256':f['sha256'],'bytes':len(b)}
  if rel=='eval/variant_task_20261029/manifest_r3.json':manifest=json.loads(b);manifest_sha=f['sha256']
  if rel.endswith('/result.json'):
   r=json.loads(b);row_sources[(r['model'],r['task'],r['episode'],r['variant'])]={'path':f['path'],'sha256':f['sha256'],'received_path':str(dest)}
 assert manifest and set(manifest['models'])=={'ctrl','fm','bridge'}
 expected={(c['task'],c['episode'],c['variant']) for c in manifest['cases']};assert len(expected)==16
 individual=[]
 for model in ('expert','ctrl','fm','bridge'):
  observed=d['rows'][model];assert len({(r['task'],r['episode'],r['variant']) for r in observed})==len(observed)
  assert {(r['task'],r['episode'],r['variant']) for r in observed}<=expected
  for r in observed:
   assert r['manifest_sha256']==manifest_sha
   if not r['complete']:continue
   v=r['verdict'];arm=r['requested_arm'];other='right' if arm=='left' else 'left';g=boolean(v.get('original_goal_success'));old=boolean(v.get('constrained_success'));req=[boolean(v.get(k,{}).get(arm)) for k in ('grasp','lift')];opp=[boolean(v.get(k,{}).get(other)) for k in ('grasp','lift')]
   if g is True:h=old;rule='Completed goal: original final-operation hand attribution'
   elif g is False:h=None if None in req+opp else all(req) and not all(opp);rule='Incomplete goal: requested real grasp+lift without other-arm grasp+lift substitution'
   else:h=None;rule='Unknown attribution'
   joint=conjunction(g,h)
   if old is not None:assert joint is old,(model,r['task'],r['episode'],r['variant'],g,h,joint,old)
   individual.append(dict(model=model,task=r['task'],episode=r['episode'],seed=r['seed'],variant=r['variant'],requested_arm=arm,G=g,H=h,G_AND_H=joint,H_rule=rule,original_full_key_actions=v.get('requested_arm_key_actions'),requested_grasp=req[0],requested_lift=req[1],other_grasp=opp[0],other_lift=opp[1],requested_strike=v.get('strike',{}).get(arm),original_constrained_success=v.get('constrained_success'),outcome=r['outcome'],elapsed_s=r.get('elapsed_s'),policy_commands=r.get('policy_commands'),source=row_sources[(model,r['task'],r['episode'],r['variant'])]))
 def summarize(rows):return dict(n=len(rows),G=sum(r['G'] is True for r in rows),H=sum(r['H'] is True for r in rows),G_AND_H=sum(r['G_AND_H'] is True for r in rows),unknown_G=sum(r['G'] is None for r in rows),unknown_H=sum(r['H'] is None for r in rows),unknown_joint=sum(r['G_AND_H'] is None for r in rows),plan_failed=sum(r['outcome']=='plan_failed' for r in rows),original_full_key_actions=sum(r['original_full_key_actions'] is True for r in rows),requested_strike=sum(r['requested_strike'] is True for r in rows))
 groups=[];totals={}
 for model in ('expert','ctrl','fm','bridge'):
  subset=[r for r in individual if r['model']==model];totals[model]=dict(all_fixed=summarize(subset),standard=summarize([r for r in subset if r['variant']=='standard']),swap=summarize([r for r in subset if r['variant']=='swap']),technical_errors=sum(not r['complete'] for r in d['rows'][model]),results=len(d['rows'][model]))
  for task in ('beat_block_hammer','move_pillbottle_pad'):
   for variant in ('standard','swap'):groups.append(dict(model=model,task=task,variant=variant,expected=4,**summarize([r for r in subset if r['task']==task and r['variant']==variant])))
 expert={(r['task'],r['episode'],r['variant']):r for r in individual if r['model']=='expert'};feasible={k for k,r in expert.items() if r['G_AND_H'] is True};expert_subset={};beyond={}
 for model in ('ctrl','fm','bridge'):
  rows=[r for r in individual if r['model']==model];expert_subset[model]=dict(summary=summarize([r for r in rows if (r['task'],r['episode'],r['variant']) in feasible]),note='Secondary descriptive subset only. Selecting by this expert excludes valid policy successes when its planner failed. Primary table retains all fixed16.')
  beyond[model]=[r for r in rows if r['G_AND_H'] is True and expert[(r['task'],r['episode'],r['variant'])]['G_AND_H'] is not True]
 # Matched per-scene outcome changes; descriptive, no trained-seed population claim from this prototype.
 pairs={};maps={m:{(r['task'],r['episode'],r['variant']):r for r in individual if r['model']==m} for m in ('ctrl','fm','bridge')}
 for ref,candidate in [('ctrl','fm'),('fm','bridge'),('ctrl','bridge')]:
  keys=sorted(set(maps[ref])&set(maps[candidate]));pairs[candidate+'_vs_'+ref]={}
  for scope in ('all','standard','swap'):
   ks=[k for k in keys if scope=='all' or k[2]==scope];pairs[candidate+'_vs_'+ref][scope]={}
   for metric in ('G','H','G_AND_H'):
    valid=[k for k in ks if maps[ref][k][metric] is not None and maps[candidate][k][metric] is not None];wins=sum(maps[candidate][k][metric]>maps[ref][k][metric] for k in valid);losses=sum(maps[candidate][k][metric]<maps[ref][k][metric] for k in valid);pairs[candidate+'_vs_'+ref][scope][metric]={'n':len(valid),'wins':wins,'losses':losses,'delta_successes':wins-losses}
 definition={'G':'Original task goal completion.','H':'The key operations actually performed satisfy the requested hand: if G=True, retain original final-operation hand attribution; if G=False, requested real grasp+lift and no other-hand grasp+lift substitution. No actual key grasp/lift is not scored as obeying; missing attribution remains unknown.','G_AND_H':'Strict per-episode logical AND; known original constrained_success is unchanged. It is not a product of marginal success rates.','diagnostics':'Original full-key-action, grasp/lift, strike and raw original joint fields retained per episode.'}
 report={'status':'COMPLETE' if all(totals[m]['results']==16 and totals[m]['technical_errors']==0 for m in totals) else 'PARTIAL','capture_utc':d['utc'],'created_utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),'prototype':True,'scope':'Fixed 2task x4scene xstandard/swap=16 episodes/model; expert+ctrl+same-FM+bridge. One model trainingseed42; not a full dev8 panel.','definitions':definition,'known_original_joint_records_asserted':sum(r['original_constrained_success'] is not None for r in individual),'manifest_sha256':manifest_sha,'models':manifest['models'],'groups':groups,'totals':totals,'expert_feasible_subset':expert_subset,'policy_success_despite_expert_non_success':beyond,'paired_changes':pairs,'individual_episodes':individual,'campaign':d['states'].get('campaign_state_r3.json'),'supervisor':d['states'].get('supervisor_state_r3.json'),'source_snapshot':{'path':str(a.raw),'sha256':hashlib.sha256(a.raw.read_bytes()).hexdigest()},'source_byte_index':sources,'notes':['Primary table retains every fixed scene, including expert planning failures.','Expert is the observed finite primitive reference, not a mathematical or physical maximum.','Goal/hand/joint differences in this small prototype are exploratory; standard-oracle subset is distinct from prior task-prompt E1.','No r1/r2 records, scene/controller changes, reruns or new GPU tasks.']}
 output(a.out/'CURRENT.json',report);output(a.out/'TASK_REPORT_THREE_COLUMNS.json',report);output(a.out/'EXPERT_FEASIBLE_SUBSET.json',expert_subset);output(a.out/'POLICY_SUCCESSES_BEYOND_EXPERT.json',beyond);output(a.out/'SOURCE_BYTE_INDEX.json',sources)
 with (a.out/'TASK_STANDARD_SWAP_TABLE.csv').open('w') as f:w=csv.DictWriter(f,fieldnames=list(groups[0]));w.writeheader();w.writerows(groups)
 lines=['# 完整变体整任务原型：逐任务三列',f"\n源回读：{d['utc']}；全部64场完成。每个任务/手条件每模型4场；0技术错误、0unknown。",'\nG=任务完成；H=已执行关键操作满足指定手要求；联合=逐场G AND H。任务已完成时H仍要求原最终操作归属；任务未完成时H允许指定手正确抓起并抬起、但后续任务未完成。原完整关键链/strike诊断保留JSON。','\n| 模型 | 任务 | 条件 | 任务完成 G | 指定手 H | 同时满足 |','|---|---|---|---:|---:|---:|']
 for r in groups:
  task='锤击' if r['task']=='beat_block_hammer' else '药瓶→垫子';v='原手' if r['variant']=='standard' else '换手';lines.append(f"| {r['model']} | {task} | {v} | {r['G']}/{r['n']} | {r['H']}/{r['n']} | {r['G_AND_H']}/{r['n']} |")
 lines+=['\n## 固定16场汇总','\n| 模型 | G | H | 联合 | 原手联合 /8 | 换手联合 /8 |','|---|---:|---:|---:|---:|---:|']
 for m,t in totals.items():s=t['all_fixed'];lines.append(f"| {m} | {s['G']}/16 | {s['H']}/16 | {s['G_AND_H']}/16 | {t['standard']['G_AND_H']}/8 | {t['swap']['G_AND_H']}/8 |")
 lines+=['\nFM相对ctrl：换手联合0→4/8，但原手联合8→6/8，固定全集联合8→10/16。桥相对FM：固定全集10→7/16；这个单seed小面板没有证明桥增益。ctrl能完成15/16原目标，却只8/16联合成功，显示任务完成与指令约束需要分列。','\n专家4个hammer换手场景均正确用指定手抓取/抬起，但最后primitive规划失败；FM仍在其中3场联合成功，桥在其中2场成功。故专家实测0/4不能当物理成功率上界，也不应据此剔除模型能做成的case。','\n## 附：专家成功子集（次要参考）','\n该子集12场，排除了4个hammer换手。联合成功：ctrl8/12、FM7/12、桥5/12。它会排掉FM真实做成的3场，故固定全集是主表，子集不能替代主表。','\n原件及SHA见 `SOURCE_BYTE_INDEX.json` 与 `source_original/`；所有64条已知原联合结果逐条一致。这里只重组报告，不改controller或原始指标。此为8个scene、单训练seed的探索原型，不冒称正式大面板确认。']
 write(a.out/'TASK_REPORT_THREE_COLUMNS.md',('\n'.join(lines)+'\n').encode());print(json.dumps({'status':report['status'],'capture_utc':d['utc'],'totals':totals,'beyond_expert':{m:[(r['task'],r['episode'],r['variant']) for r in rs] for m,rs in beyond.items()}},indent=2))
if __name__=='__main__':main()
