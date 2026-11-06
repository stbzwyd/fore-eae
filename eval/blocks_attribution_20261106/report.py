"""CPU census; missing block poses are unknown, never inferred from failure."""
from pathlib import Path
import collections,datetime,json,os,sys
E=Path(__file__).resolve().parents[2];OUT=E/'validation/blocks_attribution_20261106';TASK='blocks_ranking_size'
MODEL_PATTERNS=[('B0','robotwin2_clean50x50_seed42_50k/30000'),('FM42','motiona100_20261027_v2_push_s42/5000'),('FM42','motion_data_v2_push_s42/5000'),('P','sep2x2_20261105_plain_s42/4000'),('bn42','craft_20261101_obj14_fmonly_s42/4000'),('bn43','craft_20261104_obj14_fmonly_s43/4000')]
def main():
 import numpy as np
 OUT.mkdir(exist_ok=True,parents=True)
 replay={}
 for p in (E/'validation/hard3_20261106_ranking_videos').glob('scene*/replay_result.json'):
  r=json.loads(p.read_text())
  if r.get('success_matches') and r.get('ranking_diagnostics'):replay[str(Path(r['source'])/'result.json')]=r['ranking_diagnostics']
 for p in (OUT/'reconstructed').glob('*.json'):
  if p.name.endswith('_error.json'):continue
  r=json.loads(p.read_text())
  if r.get('usable') and r.get('ranking_diagnostics'):replay[r['source']]=r['ranking_diagnostics']
 roots=[E/'eval/results',E/'validation/hard3_20261105/a100_runtime/results',E/'validation/bn42_confirm_20261105/runtime/results']
 shared=Path('/data/yandong.wang/workspace/fore/h20_shared_20261104/eval/results')
 if shared.exists():roots.append(shared)
 roots.append(OUT/'source_packets')
 mapping=json.loads((OUT/'SOURCE_MAP.json').read_text()) if (OUT/'SOURCE_MAP.json').exists() else {}
 original_source={v:k for k,v in mapping.items()}
 rows=[]
 for root in roots:
  for p in root.glob('*/'+TASK+'/episode*/result.json'):
   r=json.loads(p.read_text());m=next((n for n,s in MODEL_PATTERNS if s in r.get('checkpoint','')),None)
   if not m or not r.get('complete') or r.get('arm')!='fixed' or r.get('prompt_condition') not in [None,'original']:continue
   if r.get('guidance_scale',1.)!=1. or 'cfg' in p.parts[-4].lower() or 'blind_' in p.parts[-4]:continue
   source=original_source.get(str(p),str(p))
   d=r.get('ranking_diagnostics') or replay.get(source);grip=None;npz=p.with_name('physical_trajectory.npz')
   if npz.exists():
    with np.load(npz,allow_pickle=False) as z:
     if 'command_drive_after' in z.files and len(z['command_drive_after']):grip=[bool(x>.8) for x in z['command_drive_after'][-1,[6,13]]]
   if d:grip=d['grippers_open']
   labels=dict(wrong_order=None if d is None else not d['order_correct'],not_in_row=None if d is None else not d['row_alignment_ok'],spacing_exceeded=None if d is None else not d['spacing_ok'],timeout=bool(not r['success'] and r['steps']>=r['step_limit']),gripper_not_open=None if grip is None else not all(grip))
   if r['success']:
    for k in ['wrong_order','not_in_row','spacing_exceeded']:labels[k]=False
   rows.append(dict(model=m,environment='hard' if r.get('task_config')=='demo_randomized' else 'clean',run=p.parts[-4],episode=r['episode'],seed=r['seed'],success=r['success'],steps=r['steps'],step_limit=r['step_limit'],labels=labels,order_correct=(d['order_correct'] if d else True if r['success'] else None),grippers_open=grip,final_block_xyz=d.get('block_xyz_large_medium_small') if d else None,last_placement_command=None,last_placement_status='Not saved in existing E1 telemetry; replay traces retain release proxies separately',source=source,pose_evidence='read-only native diagnostic' if r.get('ranking_diagnostics') else 'validated saved-action replay' if d else 'MISSING'))
 groups=collections.defaultdict(list)
 for r in rows:groups[r['model'],r['environment'],r['run']].append(r)
 summary=[]
 for (model,env,run),rr in sorted(groups.items()):
  failed=[r for r in rr if not r['success']];summary.append(dict(model=model,environment=env,run=run,n=len(rr),success=sum(r['success'] for r in rr),failed=len(failed),causes={k:dict(count=sum(r['labels'][k] is True for r in failed),unknown=sum(r['labels'][k] is None for r in failed)) for k in ['wrong_order','not_in_row','spacing_exceeded','timeout','gripper_not_open']},order_correct_known=sum(r['order_correct'] is True for r in rr),order_unknown=sum(r['order_correct'] is None for r in rr),source_rows=rr))
 for s in summary:
  known=s['n']-s['order_unknown'];s['order_only_rate_known']=s['order_correct_known']/known if known else None;s['order_only_rate']=s['order_correct_known']/s['n'] if not s['order_unknown'] else None;s['order_only_rate_bounds']=[s['order_correct_known']/s['n'],(s['order_correct_known']+s['order_unknown'])/s['n']]
 value=dict(utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),overlapping_failure_flags=True,official_success_unchanged=True,rows=rows,summary=summary,note='No causal claim from timeout alone. Missing object XY never guessed. Duplicate runs/noise/batches remain separate.')
 stamp=datetime.datetime.now().strftime('%Y%m%dT%H%M%S');p=OUT/(stamp+'.json');p.write_text(json.dumps(value,indent=2)+'\n')
 text=['# 积木排序逐场归因（CPU已有证据）','','五类允许重叠。每项写已知失败数量/未知数量；未知不记成没有该问题。顺序率在坐标齐全前不填点估计。正式成功率不改。','','|模型|环境/运行|成功/n|顺序错/未知|未成行/未知|间距超/未知|超时/未知|夹爪未开/未知|','|---|---|---|---|---|---|---|---|']
 for s in summary:
  cs=s['causes'];text.append('|'+ '|'.join([s['model'],s['environment']+' / '+s['run'],f"{s['success']}/{s['n']}"]+[f"{cs[k]['count']}/{cs[k]['unknown']}" for k in cs])+'|')
 text += ['', '## 只看顺序（辅助，不替代正式成功率）', '', '|模型|环境/运行|顺序正确/已知|未知|完整顺序率或上下界|','|---|---|---|---|---|']
 for s in summary:
  lo,hi=s['order_only_rate_bounds'];text.append(f"|{s['model']}|{s['environment']} / {s['run']}|{s['order_correct_known']}/{s['n']-s['order_unknown']}|{s['order_unknown']}|{lo:.1%}–{hi:.1%}|")
 (OUT/(stamp+'.md')).write_text('\n'.join(text)+'\n');(OUT/'LATEST.json').write_text(json.dumps(dict(report=str(p),markdown=str(OUT/(stamp+'.md')),rows=len(rows),groups=len(summary)))+'\n');print(json.dumps(dict(rows=len(rows),groups=len(summary),report=str(p))))
if __name__=='__main__':main()
