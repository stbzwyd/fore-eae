"""Deploy only the finite early-E0 source through an already authenticated route."""
from pathlib import Path
import datetime
import hashlib
import io
import json
import shlex
import subprocess
import tarfile

HERE=Path(__file__).resolve().parent
E=HERE.parents[1]
REL='validation/scaleup_20261104/'
NAMES=['early_eval_queue.py','early_launch_eval.py','generate_eval_scenes.py','prepare_eval.py',
       'launch_eval.py','cf_feasibility_worker.py','analyze_e0.py','e0_cohorts.py','report_e0_support.py',
       'EVAL_PLAN.json','TRAIN_DATA_MANIFEST.json','MODEL_EXPOSURE_20261104.json',
       'EARLY_EVAL_README.md','E0_UNSEEN_ADDENDUM_20261104.md']
FILES=[REL+n for n in NAMES]+['training/scaleup_20261104/train_runner.py','training/craft_20261031/train_runner.py']

def main():
    models=json.loads((E/REL/'MODEL_REGISTRY.json').read_text())
    models={k:models[k] for k in ('ctrl42','fm42','bottleneck42')}
    models.update(json.loads((E/REL/'MODEL_REGISTRY_CALIBRATION.json').read_text()))
    output=io.BytesIO()
    with tarfile.open(fileobj=output,mode='w:gz') as t:
        for p in FILES:t.add(E/p,arcname=p,recursive=False)
    blob=output.getvalue();digest=hashlib.sha256(blob).hexdigest()
    manifest={p:hashlib.sha256((E/p).read_bytes()).hexdigest() for p in FILES}
    stamp=datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%dT%H%M%SZ')
    code='''from pathlib import Path
import io,tarfile,hashlib,json,shutil,subprocess,sys,os
E=Path('/data/yandong.wang/workspace/fore/v2/runs/20261020_eae')
R=Path('/data/yandong_claude_xfer/fore_eae/validation/scaleup_20261104_early_h20')
R.mkdir(parents=True,exist_ok=True)
data=sys.stdin.buffer.read()
assert hashlib.sha256(data).hexdigest()==DIGEST,'Transfer checksum mismatch'
archive=R/'deploy'/('source_'+STAMP+'.tar.gz');archive.parent.mkdir(exist_ok=True)
with archive.open('xb') as f:f.write(data)
with tarfile.open(fileobj=io.BytesIO(data),mode='r:gz') as t:
 for item in t.getmembers():
  assert item.name in MANIFEST and item.isfile()
  value=t.extractfile(item).read();assert hashlib.sha256(value).hexdigest()==MANIFEST[item.name]
  p=E/item.name;p.parent.mkdir(parents=True,exist_ok=True)
  if p.exists():assert p.read_bytes()==value,'Existing source differs: '+str(p)
  else:
   with p.open('xb') as f:f.write(value)
for m in MODELS.values():
 p=Path(m['checkpoint']);assert (p/'params/_METADATA').is_file() and (p/'assets').is_dir(),str(p)
registry=R/'DEPLOY_MODELS.json';encoded=json.dumps(MODELS,indent=2)+'\\n'
if registry.exists():assert registry.read_text()==encoded
else:registry.write_text(encoded)
source=Path('/home/yandong.wang/.cache/openpi/big_vision/paligemma_tokenizer.model')
tokenizer=R/'cache/openpi/big_vision/paligemma_tokenizer.model';tokenizer.parent.mkdir(parents=True,exist_ok=True)
if not tokenizer.exists():shutil.copy2(source,tokenizer)
assert hashlib.sha256(tokenizer.read_bytes()).hexdigest()==hashlib.sha256(source.read_bytes()).hexdigest()
script=E/'validation/scaleup_20261104/early_eval_queue.py'
plan=json.loads(subprocess.check_output(['/usr/bin/python3','-B',str(script)],text=True))
sim=E.parents[2]/'benchmarks/envs/robotwin-sim/bin/python'
probe="import sys;sys.path[:0]=[str(__import__('pathlib').Path("+repr(str(script.parent))+") ),"+repr(str(E/'eval'))+"];import analyze_e0,report_e0_support,cf_expert_report,e0_v11;print('CPU_IMPORT_OK')"
env=dict(os.environ,CUDA_VISIBLE_DEVICES='',JAX_PLATFORM_NAME='cpu',PYTHONDONTWRITEBYTECODE='1')
probe_result=subprocess.check_output([str(sim),'-B','-c',probe],env=env,text=True,stderr=subprocess.STDOUT)
receipt=dict(status='DEPLOYED',source_sha256=MANIFEST,archive_sha256=DIGEST,plan=plan,models=str(registry),cpu_imports=probe_result.strip(),gpu_started=False)
(R/'deploy'/('RECEIPT_'+STAMP+'.json')).write_text(json.dumps(receipt,indent=2)+'\\n')
print(json.dumps(receipt))
'''
    code='DIGEST='+repr(digest)+'\nSTAMP='+repr(stamp)+'\nMANIFEST='+repr(manifest)+'\nMODELS='+repr(models)+'\n'+code
    command=shlex.join(['/home/yandong.wang/a100ns.sh','/usr/bin/python3','-c',code])
    proc=subprocess.run(['/home/yandong.wang/.local/bin/fore-remote','h20-4','--purpose','deploy','--command',command],input=blob,capture_output=True,timeout=120)
    receipt=dict(utc=stamp,returncode=proc.returncode,stdout=proc.stdout.decode(errors='replace'),stderr=proc.stderr.decode(errors='replace'),archive_sha256=digest,source_sha256=manifest)
    (HERE/('DEPLOY_'+stamp+'.json')).write_text(json.dumps(receipt,indent=2)+'\n')
    print(json.dumps(receipt));raise SystemExit(proc.returncode)

if __name__=='__main__':main()
