"""H20-only binding from existing accepted jobs and verified ctrl copy."""
import copy
import hashlib
import json
from pathlib import Path
import subprocess
import sys

from build_manifest import HERE, ROOT, SHARED, write_once


def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()


def main():
    registry=json.loads((ROOT/'eval/craft_h20_20261101/REGISTRY.json').read_text())
    models={}
    for name,group in [('fm42','bns43_fm42'),('bottleneck42','bns43_control42'),('bottleneck43','bns43_control43')]:
        source=next(j for j in registry['jobs'] if j.get('model_group')==group and j['kind']=='e1')
        models[name]={k:copy.deepcopy(source[k]) for k in ('checkpoint','checkpoint_layout','checkpoint_receipt','checkpoint_evidence','service','training_seed')}
    cp=SHARED/'checkpoints/pi05_aloha_full_base/s3B_ctrl_5k_g8/5000'
    proof=SHARED/'training/small_pilots_20261105/runtime_h20/input_copy/ctrl42_COMPLETE.json'
    evidence=json.loads(proof.read_text())
    if evidence.get('status')!='COMPLETE' or Path(evidence.get('destination',''))!=cp:raise ValueError('ctrl physical copy is not complete')
    # The completed copy has per-file source/destination SHA verification.
    # Preserve that proof; this receipt binds its immutable destination stats
    # to the existing launcher rather than reading another 12GB for a new hash.
    paths=sorted(p for sub in ('params','assets') for p in (cp/sub).rglob('*') if p.is_file())
    if not paths or not (cp/'params/_METADATA').is_file():raise ValueError('ctrl checkpoint files incomplete')
    expected={r['path']:r['bytes'] for r in evidence['files']}
    if {str(p.relative_to(cp)):p.stat().st_size for p in paths}!=expected:raise ValueError('ctrl destination changed after verified copy')
    out=SHARED/'eval/blind_prompt_20261105';receipt=out/'checkpoints/ctrl42_receipt.json'
    write_once(receipt,dict(status='PASS',verified=True,checkpoint_dir=str(cp),verification='Existing physical copy completed with dual SHA256; current file-stat binding',
        source_proof=str(proof),source_proof_sha256=sha(proof),files=[dict(path=str(p.relative_to(cp)),size=p.stat().st_size,mtime_ns=p.stat().st_mtime_ns) for p in paths]))
    models['ctrl42']=dict(checkpoint=str(cp),checkpoint_layout='params_assets_verified',checkpoint_receipt=str(receipt),
        checkpoint_evidence=[dict(path=str(receipt),sha256=sha(receipt)),dict(path=str(proof),sha256=sha(proof))],service='plain',training_seed=42,
        description='B0-adapted no-CF s3 control; not raw official pretrained pi0.5')
    request=out/'MODEL_BINDING_REQUEST.json';write_once(request,models)
    subprocess.run([sys.executable,'-B',str(HERE/'bind_models.py'),'--models',str(request),'--out-dir',str(out)],check=True)


if __name__=='__main__':main()
