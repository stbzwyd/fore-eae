"""Finalize existing checkpoint bindings without changing the frozen panel."""
import argparse
import json
from pathlib import Path
from build_manifest import HERE, SHARED, jobs, write_once


def main():
    p=argparse.ArgumentParser();p.add_argument('--models',type=Path,required=True);p.add_argument('--out-dir',type=Path,default=SHARED/'eval/blind_prompt_20261105');a=p.parse_args()
    models=json.loads(a.models.read_text());manifest=json.loads((HERE/'MANIFEST.json').read_text())
    if set(models)!=set(manifest['models']):raise ValueError('Exactly four approved models required')
    for name,model in models.items():
        if model.get('status','READY') not in ('READY','COMPLETE','VERIFIED'):raise ValueError('Model binding incomplete: '+name)
        cp=Path(model['checkpoint']);receipt=Path(model['checkpoint_receipt'])
        expected={'ctrl42':('s3B_ctrl_5k_g8','5000'),'fm42':('motiona100_20261027_v2_push_s42','5000'),
                  'bottleneck42':('craft_20261101_obj14_fmonly_s42','4000'),'bottleneck43':('craft_20261104_obj14_fmonly_s43','4000')}
        if (cp.parent.name,cp.name)!=expected[name]:raise ValueError('Wrong model identity for '+name)
        if not (cp/'params/_METADATA').is_file() or not (cp/'assets').is_dir() or not receipt.is_file():raise ValueError('Incomplete existing checkpoint: '+name)
        if model['service'] not in ('plain','craft'):raise ValueError('Unexpected model architecture')
    write_once(a.out_dir/'MODELS_BOUND.json',models)
    write_once(a.out_dir/'REGISTRY_READY.json',jobs(manifest,models))
    print(json.dumps(dict(status='BOUND',models=list(models),jobs=12,gpu_started=False)))


if __name__=='__main__':main()
