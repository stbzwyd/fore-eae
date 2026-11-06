"""Read-only merge of seven model outputs; sensitivity is not correctness."""
from pathlib import Path
import json,subprocess,shlex,datetime
import numpy as np
E=Path(__file__).resolve().parents[2];W=E/'validation/lang_sensitivity_20261106'
code="""import pathlib,json
W=pathlib.Path('/data/yandong.wang/workspace/fore/h20_shared_20261104/validation/lang_sensitivity_20261106');out={}
for role in ['bn43','C']:
 for name in ['RESULT.json','rows.jsonl']:
  p=W/role/name
  if p.exists():out[role+'/'+name]=p.read_text()
S=pathlib.Path('/data/yandong.wang/workspace/fore/h20_shared_20261104');v=json.loads((S/'eval/blind_prompt_20261105/runtime/CURRENT.json').read_text());out['layer4.json']=json.dumps({n:dict(status=r['status'],out=r['actual_out'],summary=json.loads((pathlib.Path(r['actual_out'])/'summary.json').read_text())) for n,r in v['jobs'].items()});print(json.dumps(out))
"""
r=subprocess.run(['/home/yandong.wang/.local/bin/fore-remote','h20-4','--purpose','status','--command','python3 -c '+shlex.quote(code)],capture_output=True,text=True,timeout=45);r.check_returncode();v=json.loads(r.stdout)
for name,text in v.items():
 p=W/('H20_LAYER4_COMPLETE.json' if name=='layer4.json' else name);p.parent.mkdir(exist_ok=True,parents=True)
 if not p.exists():p.write_text(text)
metrics={};lines=['# 离线语言敏感度：固定观测、固定噪声、真实14维','','来源是已有标准任务专家观测缓存，不是旧E1 rollout的原始相机观测。每任务20帧，共160帧；hammer在E0缓存不可用，使用现成训练示范的观测，原命令取冻结E1面板。只做推理、不训练、不仿真，七模型共享同一输入和初始噪声。','','L2是50×14动作块的Frobenius范数；括号为RMS。更敏感不等于跟随正确，也不能独立证明视觉捷径。','','|模型|原→空 中位L2（RMS）|原→错 中位L2（RMS）|机器|','|---|---|---|---|']
for role in ['ctrl42','FM42','P','bn42','bn43','C','S']:
 p=W/role/'RESULT.json'
 if not p.exists():continue
 a=json.loads(p.read_text());rows=[json.loads(s) for s in (p.parent/'rows.jsonl').read_text().splitlines() if s];m=a['metrics'];by={}
 for t in sorted({r['task'] for r in rows}):
  rr=[r for r in rows if r['task']==t];by[t]={k:dict(zip(['p10','p25','median','p75','p90'],np.quantile([r[k] for r in rr],[.1,.25,.5,.75,.9]).tolist())) for k in ['empty_l2','wrong_l2','empty_rms','wrong_rms']}
 host='H20-4' if role in ['bn43','C'] else 'A100-2';metrics[role]=dict(result=a,by_task=by,machine=host)
 lines.append(f"|{role}|{m['empty_l2']['median']:.3f}（{m['empty_rms']['median']:.4f}）|{m['wrong_l2']['median']:.3f}（{m['wrong_rms']['median']:.4f}）|{host}|")
lines += ['','观察：bn42/43去掉语言的变化比ctrl大；但P和C同样很敏感，FM换错语言的中位变化并不小于瓶颈。S对错指令的变化较小。没有“全部基线都不看语言”的结论；结构效果仍以配对行为评测为准。','实际E1观测的被动采集已接到后续6000/9000的E1入口；不会改已有C/S或旧评测。']
(W/'SUMMARY.json').write_text(json.dumps(dict(status='COMPLETE' if len(metrics)==7 else 'PARTIAL',utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),models=metrics),indent=2)+'\n');(W/'REPORT.md').write_text('\n'.join(lines)+'\n');print('OFFLINE_MODELS',len(metrics))
