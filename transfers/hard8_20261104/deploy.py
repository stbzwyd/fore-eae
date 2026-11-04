"""Send new hard8 sources via the existing authenticated route, then queue CPU wait."""
import datetime
import hashlib
import io
import json
from pathlib import Path
import shlex
import subprocess
import tarfile

HERE = Path(__file__).resolve().parent
E = HERE.parents[1]
PREFIX = 'eval/hard8_20261104/'


def main():
    files = [PREFIX+p.name for p in sorted((E/PREFIX).glob('*.py'))]
    files += [PREFIX+p for p in ['PLAN.json', 'EVAL_PLAN.json', 'MODEL_REGISTRY.json']]
    manifest = {p: hashlib.sha256((E/p).read_bytes()).hexdigest() for p in files}
    output = io.BytesIO()
    with tarfile.open(fileobj=output, mode='w:gz') as archive:
        for path in files:
            archive.add(E/path, arcname=path, recursive=False)
    payload = output.getvalue()
    digest = hashlib.sha256(payload).hexdigest()
    stamp = datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%dT%H%M%SZ')
    remote = r'''
from pathlib import Path
import hashlib,io,json,os,subprocess,sys,tarfile,time
E=Path('/data/yandong.wang/workspace/fore/v2/runs/20261020_eae')
R=Path('/data/yandong_claude_xfer/fore_eae/validation/hard8_20261104_h20')
R.mkdir(parents=True,exist_ok=True)
raw=sys.stdin.buffer.read()
assert hashlib.sha256(raw).hexdigest()==DIGEST,'Transport hash mismatch'
deploy=R/'deploy';deploy.mkdir(exist_ok=True)
with (deploy/('source_'+STAMP+'.tar.gz')).open('xb') as stream:stream.write(raw)
with tarfile.open(fileobj=io.BytesIO(raw),mode='r:gz') as bundle:
 for member in bundle.getmembers():
  assert member.name in MANIFEST and member.isfile()
  data=bundle.extractfile(member).read()
  assert hashlib.sha256(data).hexdigest()==MANIFEST[member.name]
  dest=E/member.name;dest.parent.mkdir(parents=True,exist_ok=True)
  if dest.exists():assert dest.read_bytes()==data,'Existing source differs: '+str(dest)
  else:
   with dest.open('xb') as stream:stream.write(data)
prior=Path('/data/yandong_claude_xfer/fore_eae/validation/scaleup_20261104_early_h20')
models=json.loads((prior/'DEPLOY_MODELS.json').read_text())
models={k:models[k] for k in ('fm42','bottleneck42','b0_calibration')}
for model in models.values():
 cp=Path(model['checkpoint']);assert (cp/'params/_METADATA').is_file() and (cp/'assets').is_dir(),str(cp)
registry=R/'DEPLOY_MODELS.json';text=json.dumps(models,indent=2)+'\n'
if registry.exists():assert registry.read_text()==text
else:registry.write_text(text)
tokenizer=R/'cache/openpi/big_vision/paligemma_tokenizer.model'
tokenizer.parent.mkdir(parents=True,exist_ok=True)
source=prior/'cache/openpi/big_vision/paligemma_tokenizer.model'
if not tokenizer.exists():
 import shutil
 shutil.copy2(source,tokenizer)
assert tokenizer.read_bytes()==source.read_bytes()
fore=E.parents[2]
assets=fore/'benchmarks/RoboTwin2/assets'
textures=len(list((assets/'background_texture/unseen').glob('*.png')))
assert textures>0,'Randomized background textures missing'
assert (assets/'objects/objaverse/list.json').is_file(),'Randomized clutter catalog missing'
script=E/'eval/hard8_20261104/campaign_queue.py'
plan=json.loads(subprocess.check_output(['/usr/bin/python3','-B',str(script)],text=True))
env=dict(os.environ,CUDA_VISIBLE_DEVICES='',JAX_PLATFORMS='cpu',PYTHONDONTWRITEBYTECODE='1')
sim=fore/'benchmarks/envs/robotwin-sim/bin/python'
code="import sys;sys.path[:0]="+repr([str(script.parent),str(E/'validation/scaleup_20261104'),str(E/'eval')])+";import runtime,worker,generate,report,cf_feasibility_worker;print('CPU_IMPORT_OK')"
imports=subprocess.check_output([str(sim),'-B','-c',code],env=env,text=True,stderr=subprocess.STDOUT)
runtime=R/'runtime';runtime.mkdir(exist_ok=True)
def ident(pid):return dict(pid=pid,start_ticks=int(Path('/proc',str(pid),'stat').read_text().rsplit(')',1)[1].split()[19]))
start=R/'STARTED.json'
existing=json.loads(start.read_text()) if start.exists() else {}
active=False
try:active=ident(existing['owner']['pid'])==existing['owner']
except (OSError,KeyError):pass
if active:
 receipt=existing
else:
 log=R/('supervisor_'+STAMP+'.log')
 command=['/usr/bin/python3','-u','-B',str(script),'--supervise','--root',str(R),'--models',str(registry)]
 with log.open('x') as stream:
  child=subprocess.Popen(command,cwd=E,stdin=subprocess.DEVNULL,stdout=stream,stderr=subprocess.STDOUT,start_new_session=True)
 receipt=dict(status='SUPERVISOR_STARTED',owner=ident(child.pid),command=command,log=str(log),utc=STAMP,gpu_started=False)
 start.write_text(json.dumps(receipt,indent=2)+'\n')
result=dict(status='DEPLOYED_WAIT_CHAIN',source_sha256=MANIFEST,archive_sha256=DIGEST,plan=plan,
 cpu_imports=imports.strip(),randomized_texture_count=textures,start=receipt,shared_output=str(R),existing_workers_unchanged=True)
(deploy/('RECEIPT_'+STAMP+'.json')).write_text(json.dumps(result,indent=2)+'\n')
print(json.dumps(result))
'''
    program = 'MANIFEST='+repr(manifest)+'\nDIGEST='+repr(digest)+'\nSTAMP='+repr(stamp)+'\n'+remote
    command = shlex.join(['/home/yandong.wang/a100ns.sh', '/usr/bin/python3', '-c', program])
    proc = subprocess.run(['/home/yandong.wang/.local/bin/fore-remote', 'h20-4', '--purpose', 'deploy',
        '--command', command], input=payload, capture_output=True, timeout=90)
    receipt = dict(utc=stamp, returncode=proc.returncode, stdout=proc.stdout.decode(errors='replace'),
        stderr=proc.stderr.decode(errors='replace'), source_sha256=manifest, archive_sha256=digest)
    (HERE/('DEPLOY_'+stamp+'.json')).write_text(json.dumps(receipt, indent=2)+'\n')
    print(json.dumps(receipt))
    raise SystemExit(proc.returncode)


if __name__ == '__main__':
    main()
