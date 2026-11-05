"""Deploy only pilot sources and absent dependencies; no GPU work here."""
from pathlib import Path
import base64, hashlib, json, subprocess, shlex, zlib
HERE=Path(__file__).resolve().parent; ROOT=HERE.parents[1]
files={}
for base in ['training/dependencies','training/loss_variants','training/craft_20261031',
             'training/craft_20261101_objective_fix','training/craft_20261102_gpu_recovery']:
    for p in (ROOT/base).rglob('*.py'):
        if '__pycache__' not in p.parts: files[str(p.relative_to(ROOT))]=p.read_bytes()
for name in ['training/eae_config.py','training/scaleup_20261104/launch.py','training/scaleup_20261104/scale_model.py',
             'eval/gpu_pool_20261104/admission.py','eval/gpu_pool_20261104/admission_policy.json','eval/gpu_pool_20261104/h20_dispatch.py']:
    files[name]=(ROOT/name).read_bytes()
source={}
for base in ['src','scripts','packages/openpi-client/src']:
    for p in (ROOT/'code/pi05'/base).rglob('*'):
        if p.is_file() and '__pycache__' not in p.parts:
            rel=str(p.relative_to(ROOT/'code/pi05')); source[rel]=hashlib.sha256(p.read_bytes()).hexdigest()
            files['training/small_pilots_20261105/openpi_source/'+rel]=p.read_bytes()
manifest=dict(files=source,source=dict(upstream_revision='264b426e778b37ed390ca88f11bfdc4a025824df',
    source_origin=str(ROOT/'code/pi05'),deployment='independent pilot copy; original code unmodified'))
(HERE/'H20_SOURCE_MANIFEST.json').write_text(json.dumps(manifest,indent=2)+'\n')
for p in [*HERE.glob('*.py'),*HERE.glob('H20_*.json'),*HERE.glob('PAUSED*.json'),*HERE.glob('RESUMED*.json'),HERE/'README_H20.md',HERE/'MODA_FRAME_PLAN.json',HERE/'query_init_mean.npy',* (HERE/'h20_exec').glob('*.py'),*(ROOT/'training/sep2x2_20261105').glob('*.py'),*(ROOT/'training/sep2x2_20261105').glob('S_*.json')]:
    files[str(p.relative_to(ROOT))]=p.read_bytes()
packed=zlib.compress(json.dumps({k:base64.b64encode(v).decode() for k,v in files.items()}).encode(),9)
script='''import pathlib,json,base64,zlib,sys,hashlib,os,datetime
os.umask(0)
E=pathlib.Path('/data/yandong.wang/workspace/fore/v2/runs/20261020_eae')
L=pathlib.Path('/home/yandong.wang/a100root')/str(E).lstrip('/')
files=json.loads(zlib.decompress(sys.stdin.buffer.read())); changed=[]; reused=[]
for name,encoded in files.items():
 data=base64.b64decode(encoded)
 for root in [E]+([L] if name.startswith(('training/small_pilots_20261105/','training/sep2x2_20261105/')) or name=='eval/gpu_pool_20261104/h20_dispatch.py' else []):
  p=root/name
  if p.exists() and p.read_bytes()==data: reused.append(str(p));continue
  if p.exists() and not name.startswith(('training/small_pilots_20261105/','training/sep2x2_20261105/')) and name!='eval/gpu_pool_20261104/h20_dispatch.py':
   raise RuntimeError('Existing dependency differs, retained: '+str(p))
  p.parent.mkdir(parents=True,exist_ok=True); t=p.with_name(p.name+'.deploy.tmp');t.write_bytes(data);t.replace(p)
  assert hashlib.sha256(p.read_bytes()).digest()==hashlib.sha256(data).digest()
  changed.append(str(p))
S=pathlib.Path('/data/yandong.wang/workspace/fore/h20_shared_20261104')
src=L.parent/'20261019_pi05_control_confirmation/checkpoints/pi05_aloha_full_base/robotwin2_clean50x50_seed42_50k/30000/assets/fore/robotwin2_clean50x50_official_pi05/norm_stats.json'
dst=S/'assets/official_training/pi05_aloha_full_base/fore/robotwin2_clean50x50_official_pi05/norm_stats.json'
if not dst.exists():
 dst.parent.mkdir(parents=True,exist_ok=True);dst.write_bytes(src.read_bytes())
assert dst.read_bytes()==src.read_bytes()
print(json.dumps(dict(status='DEPLOYED',changed=len(changed),reused=len(reused),files=len(files),utc=datetime.datetime.now(datetime.timezone.utc).isoformat())))
'''
proc=subprocess.run(['/home/yandong.wang/.local/bin/fore-remote','h20-4','--purpose','deploy','--command',shlex.join(['/usr/bin/python3','-B','-c',script])],input=packed,capture_output=True,timeout=180)
(HERE/'deployment_h20/DEPLOY_OUTPUT.txt').write_bytes(proc.stdout+proc.stderr)
if proc.returncode: raise RuntimeError((proc.stdout+proc.stderr).decode(errors='replace'))
record=json.loads(proc.stdout);(HERE/'deployment_h20/SOURCE_DEPLOYED.json').write_text(json.dumps(record,indent=2)+'\n');print(json.dumps(record))
