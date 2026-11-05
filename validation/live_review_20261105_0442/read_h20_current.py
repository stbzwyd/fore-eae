from pathlib import Path
import json,datetime
E=Path('/home/yandong.wang/a100root/data/yandong.wang/workspace/fore/v2/runs/20261020_eae')
names=['bnsdev_20261104_bns43_'+m+'_e1_r0' for m in ['fm42','control42','control43']]
out={'utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),'e1':{},'aux':{}}
for name in names:
 root=E/'eval/results'/name
 sm=json.loads((root/'summary.json').read_text())
 rows=[]
 for p in sorted(root.glob('*/episode*/result.json')):
  r=json.loads(p.read_text())
  rows.append({k:r.get(k) for k in ['task','episode','complete','success','seed','language','execute','variant','replicate']})
 out['e1'][name]={'summary':sm,'rows':rows}
for rep in [0,1]:
 root=E/'eval/results'/f'craftdev_20261101_obj14_aux03_9000_e0_r{rep}'
 out['aux'][str(rep)]=json.loads((root/'summary.json').read_text())
print(json.dumps(out))