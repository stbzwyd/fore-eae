"""Small CPU checks for explicit architecture routing and frozen benchmark reuse."""
from pathlib import Path
import importlib.util,json,sys
from unittest import mock
E=Path(__file__).resolve().parents[2];W=E/'validation/p_continue_20261107';H=Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location('pnext_server_route',H/'serve.py');m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
args=['serve.py','--hard-service','pilot','--checkpoint','/unknown/new_name/9000','--port','1234','--ready','/cpu_only']
with mock.patch.object(sys,'argv',args),mock.patch.object(m.runpy,'run_path') as runner:
 m.main();assert runner.call_args.args[0]==str(E/'training/scaleup_20261104/serve_scale.py');assert sys.argv[-2:]==['--interface','raw_prefix'];assert '--hard-service' not in sys.argv;assert str(E/'training/scaleup_20261104') in sys.path
jobs=json.loads((W/'MANIFEST.json').read_text())['jobs'];assert len([j for j in jobs if not j.get('mainline_expanded') and not j.get('idle_fill_addon')])==50
assert sum(x['kind']=='held8' for x in jobs)==32
assert sum(x['kind']=='variant' and not x.get('idle_fill_addon') for x in jobs)==12
original=json.loads((E/'validation/unseen_e0_20261106/descriptors/unseen1106_P_adjust_bottle_r0.json').read_text())
new=json.loads(Path(next(x['descriptor'] for x in jobs if x['kind']=='held8' and x['model']=='P9000' and x['task']=='adjust_bottle' and x['replicate']==0)).read_text())
for key in ['tasks','episodes','expert_panel','scene_panel','scene_manifest_sha256']:assert original[key]==new[key]
manifest=json.loads((E/'training/small_pilots_20261105/A100_INSPECT_P_MAIN.json').read_text());cfg=json.loads((E/'training/p_continue_20261107/CONFIG.json').read_text())
assert cfg['resume'] and cfg['start']==4000 and cfg['end']==9000 and cfg['fsdp_devices']==4
assert cfg['batch_size']==manifest['batch_size']==64
assert 'scale_interface=\'raw_prefix\'' in cfg['model']
assert cfg['lr_schedule']=='CosineDecaySchedule(warmup_steps=200, peak_lr=2.5e-05, decay_steps=9000, decay_lr=1e-06)'
proof=dict(status='PASS',gpu_used=False,raw_prefix_selected_for_new_checkpoint_name=True,matched_frozen_held8_scene_binding=True,preserved_schedule_batch_and_resume=True,jobs=len(jobs))
(W/'CPU_CHECK.json').write_text(json.dumps(proof,indent=2)+'\n');print(json.dumps(proof))
