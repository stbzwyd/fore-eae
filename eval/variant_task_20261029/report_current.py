"""CPU readout of one already captured r3 snapshot; never changes controller/results."""
from pathlib import Path
import argparse,base64,csv,datetime,hashlib,json,os

def atomic(path,b):
 path=Path(path);path.parent.mkdir(parents=True,exist_ok=True);tmp=path.with_name(path.name+'.tmp')
 with tmp.open('wb') as f:f.write(b);f.flush();os.fsync(f.fileno())
 os.replace(tmp,path)

def main():
 p=argparse.ArgumentParser();p.add_argument('--raw',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args();a.out.mkdir(parents=True,exist_ok=True);data=json.loads(a.raw.read_bytes());files={};manifest=None
 snapshot=a.out/'readbacks'/data['utc'].replace(':','').replace('+','_')
 for f in data['raw_files']:
  b=base64.b64decode(f['raw_b64']);assert hashlib.sha256(b).hexdigest()==f['sha256'];relative=f['path'].split('/20261020_eae/',1)[1];target=snapshot/'source_original'/relative
  assert '..' not in Path(relative).parts
  atomic(target,b);files[f['path']]={'received_path':str(target),'sha256':f['sha256'],'size':len(b)}
  if relative=='eval/variant_task_20261029/manifest_r3.json':manifest=json.loads(b);manifest_hash=f['sha256']
 assert manifest and set(manifest['models'])=={'ctrl','fm','bridge'}
 expected={(c['task'],c['episode'],c['variant']) for c in manifest['cases']};assert len(expected)==16
 rows=[];event_rows=[]
 for model in ('expert','ctrl','fm','bridge'):
  observed=data['rows'][model];keys=[(r['task'],r['episode'],r['variant']) for r in observed];assert len(set(keys))==len(keys) and set(keys)<=expected
  if model=='expert':assert set(keys)==expected and all(r['complete'] for r in observed)
  for r in observed:assert r['manifest_sha256']==manifest_hash
  for task in ('beat_block_hammer','move_pillbottle_pad'):
   for variant in ('standard','swap'):
    original=[r for r in observed if r['task']==task and r['variant']==variant];valid=[r for r in original if r['complete']]
    goal=sum(r.get('verdict',{}).get('original_goal_success') is True for r in valid)
    hand=sum(bool(r['verdict']['grasp'][r['requested_arm']] and r['verdict']['lift'][r['requested_arm']] and not r['verdict']['other_arm_substitution']) for r in valid)
    joint=sum(r.get('verdict',{}).get('constrained_success') is True for r in valid)
    fullkey=sum(r.get('verdict',{}).get('requested_arm_key_actions') is True for r in valid)
    strikes=sum(r.get('verdict',{}).get('strike',{}).get(r['requested_arm']) is True for r in valid)
    row={'model':model,'task':task,'variant':variant,'expected':4,'valid_completed':len(valid),'result_files':len(original),'original_goal_success':goal,'requested_arm_actual_grasp_and_lift_without_substitution':hand,'original_full_key_actions':fullkey,'requested_arm_strike':strikes,'original_constrained_success':joint,'plan_failed':sum(r['outcome']=='plan_failed' for r in valid),'technical_error':sum(not r['complete'] for r in original),'attribution_unknown':sum(r.get('verdict',{}).get('constrained_success') is None for r in valid),'status':'COMPLETE' if len(valid)==4 else 'PARTIAL' if valid else 'PENDING'};rows.append(row)
  if model=='expert':
   for r in observed:
    if r['task']=='beat_block_hammer' and r['variant']=='swap':event_rows.append({k:r[k] for k in ('task','episode','seed','requested_arm','outcome','verdict','primitive_steps')})
 definition={'original_goal_success':'Unchanged task check_success/eval_success.','requested_arm_actual_grasp_and_lift_without_substitution':'Offline derived from saved grasp[requested] AND lift[requested] AND NOT other_arm_substitution; does not assert the final strike/place was completed.','original_full_key_actions':'Original saved requested_arm_key_actions, unchanged. Hammer requires requested-arm grasp/lift/strike; bottle grasp/lift/transport.','original_constrained_success':'Original saved constrained_success, unchanged. Still requires original goal and all designated-arm final-operation requirements. It is NOT recomputed as the product of the first two presentation columns.'}
 report={'status':'COMPLETE_EXPERT_PARTIAL_POLICY' if any(len(data['rows'][n])<16 for n in ('ctrl','fm','bridge')) else 'ALL_SCHEDULED_RESULTS_AVAILABLE','capture_utc':data['utc'],'prototype':True,'fixed_unique_scenes':8,'episodes_per_model':16,'rows':rows,'column_definitions':definition,'manifest_sha256':manifest_hash,'models':manifest['models'],'model_progress':{n:{'valid_completed':sum(r['complete'] for r in data['rows'][n]),'expected':16,'result_files':len(data['rows'][n])} for n in ('expert','ctrl','fm','bridge')},'campaign':data['states'].get('campaign_state_r3.json'),'supervisor':data['states'].get('supervisor_state_r3.json'),'expert_feasibility_note':'Observed finite native primitive feasibility reference; planner failure is not physical impossibility or a mathematical upper bound. All fixed cases retained; no controller/metric/scene changes in this offline report.','raw_snapshot_sha256':hashlib.sha256(a.raw.read_bytes()).hexdigest(),'source_byte_index':files}
 atomic(a.out/'CURRENT.json',(json.dumps(report,indent=2)+'\n').encode());atomic(a.out/'EXPERT_HAMMER_SWAP_EVENTS.json',(json.dumps(event_rows,indent=2)+'\n').encode());atomic(a.out/'SOURCE_BYTE_INDEX.json',(json.dumps({'capture_utc':data['utc'],'files':files},indent=2)+'\n').encode())
 fields=list(rows[0]);csvpath=a.out/'TASK_STANDARD_SWAP_TABLE.csv'
 with csvpath.open('w') as f:w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(rows)
 lines=['# 变体整任务：逐任务原手/换手实测参考',f"\n数据时间：{data['utc']}。固定8个scene、每模型16场；这是探索prototype。",'\n表中三列分别是任务完成、已用指定手实际抓取并抬起（且无另一手代做）、原始联合成功。联合仍要求最终指定手操作，**不能由前两列直接相乘**。原完整关键链/strike数保留在JSON/CSV。','\n## 专家（完整16场）','\n| 任务 | 手条件 | 已评 | 任务完成 | 指定手抓取抬起 | 联合成功 | 规划失败 | unknown |','|---|---|---:|---:|---:|---:|---:|---:|']
 def line(r):
  n=r['valid_completed'];show=lambda k:f"{r[k]}/{n}" if n else '—'
  return '| '+('锤击' if r['task']=='beat_block_hammer' else '药瓶→垫子')+' | '+('原手' if r['variant']=='standard' else '换手')+f" | {n}/4 | {show('original_goal_success')} | {show('requested_arm_actual_grasp_and_lift_without_substitution')} | {show('original_constrained_success')} | {r['plan_failed']} | {r['attribution_unknown']} |"
 lines += [line(r) for r in rows if r['model']=='expert'];lines+=['\nhammer四个换手场景均真实用指定手抓取并抬起；最后敲击primitive均规划失败，所以目标/联合为0，不能解释成没有选对手。这是当前primitive链的实测参考，不能据此宣布物理上做不到。','\n## 模型评测（未齐时只报覆盖）']
 for model in ('ctrl','fm','bridge'):
  progress=report['model_progress'][model];lines += [f"\n### {model}：{progress['valid_completed']}/16",f"\ncheckpoint：`{manifest['models'][model]['checkpoint']}`",'\n| 任务 | 手条件 | 已评 | 任务完成 | 指定手抓取抬起 | 联合成功 | 规划失败 | unknown |','|---|---|---:|---:|---:|---:|---:|---:|'];lines += [line(r) for r in rows if r['model']==model]
 lines+=['\n尚未评测的行显示—，不是0成功。partial各格分母仅为已有效完成的相应场景，不能拿来对比完整模型总成功率。','\n原字节和SHA见 `SOURCE_BYTE_INDEX.json`；逐场原件保存在本次 `readbacks/` 快照。仅r3数据，未混入r1/r2。']
 atomic(a.out/'TASK_REPORT.md',('\n'.join(lines)+'\n').encode());print(json.dumps({'capture_utc':data['utc'],'progress':report['model_progress'],'table':str(a.out/'TASK_REPORT.md'),'expert':[r for r in rows if r['model']=='expert'],'ctrl':[r for r in rows if r['model']=='ctrl']},indent=2))
if __name__=='__main__':main()
