import pathlib,json,ast,sys,os
E=pathlib.Path(__file__).resolve().parents[2];H=pathlib.Path(__file__).resolve().parent
sys.path.insert(0,str(E/'training'));import eae_config;eae_config.prepare_imports()
from openpi.training.optimizer import CosineDecaySchedule
old=json.loads((E/'training/craft_tuning_20261103/CONFIG_ACCEPTANCE.json').read_text())['configurations']['control']['schedule'];new=json.loads((H/'CONFIG.json').read_text())['lr_schedule'];assert old==new
parse=lambda s:{k.arg:ast.literal_eval(k.value) for k in ast.parse(s,mode='eval').body.keywords}
a=CosineDecaySchedule(**parse(old)).create();b=CosineDecaySchedule(**parse(new)).create()
rows=[dict(native_optimizer_count=i,update_number=i+1,old_lr=float(a(i)),resume_lr=float(b(i)),abs_diff=abs(float(a(i))-float(b(i)))) for i in [4000,4001,5999,7999,8999]]
assert all(r['abs_diff']<=1e-9 for r in rows)
(H/'runtime/LR_MATCH.json').write_text(json.dumps(dict(status='PASS',rows=rows,effective_check_loss=0,reason='craft_fm_only forward returns only FM; historical config fields preserved'),indent=2)+'\n');print('LR_MATCH_PASS')
