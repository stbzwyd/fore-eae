"""Canonical-name/path check; reuse the unchanged model's passing CPU evidence."""
import os
os.environ.update(CUDA_VISIBLE_DEVICES='',JAX_PLATFORMS='cpu',OMP_NUM_THREADS='2',OPENBLAS_NUM_THREADS='1')
from pathlib import Path
import dataclasses
import hashlib
import importlib.util
import json
import sys

HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[1]
sys.path.insert(0,str(HERE))
spec=importlib.util.spec_from_file_location('ioq_config_check_launcher',HERE/'launch.py')
launch=importlib.util.module_from_spec(spec);spec.loader.exec_module(launch)
proof=json.loads((HERE/'CPU_CHECK.json').read_text())
assert proof['status']=='PASS' and proof['actual_tiny_gemma_forward_checks']==3
model_sha=hashlib.sha256((HERE/'textquery_model.py').read_bytes()).hexdigest()
assert model_sha==proof['source_sha256']['textquery_model.py']
assert launch.NAME=='ioq_20261109_bn32_s42'
stages={}
for stage in ('s1','main'):
    cfg=launch.configure(stage=stage,fsdp_devices=4,
        checkpoint_root=ROOT.parents[2]/'h20_shared_20261104/checkpoints')
    assert cfg.seed==42 and cfg.batch_size==64 and cfg.fsdp_devices==4
    assert cfg.exp_name==launch.NAME+('_s1' if stage=='s1' else '')
    assert cfg.num_train_steps==(1000 if stage=='s1' else 9000)
    assert cfg.model.craft_fm_only and (cfg.model.craft_skill_queries,cfg.model.craft_state_queries)==(32,32)
    assert cfg.weight_loader.base_init==(stage=='s1') and not cfg.resume
    if stage=='s1':assert Path(cfg.weight_loader.params_path).exists()
    else:assert str(cfg.weight_loader.params_path).endswith('/'+launch.NAME+'_s1/1000/params')
    smoke=launch.coverage.smoke_config(cfg,50,runtime_root=HERE/'runtime')
    assert smoke.num_train_steps==50 and smoke.exp_name!=cfg.exp_name and smoke.checkpoint_base_dir!=cfg.checkpoint_base_dir
    stages[stage]=dict(exp_name=cfg.exp_name,steps=cfg.num_train_steps,init=cfg.weight_loader.params_path,
        checkpoint_dir=str(cfg.checkpoint_dir),fsdp_devices=4,batch_size=64,seed=42,optimizer_reset=True)
manifest=ROOT/'training/coverage_20261109/data_manifests/small8_h20.json'
data=json.loads(manifest.read_text());assert data['sampler']=='native' and data['cf_fraction']==.25 and data['counts']['frames']==82800
registry=json.loads((HERE/'REGISTRY.json').read_text());assert len(registry['jobs'])==1 and registry['jobs'][0]['name']==launch.NAME
result=dict(status='PASS',name=launch.NAME,authorization=registry['authorization'],tested_model_sha256=model_sha,
    cpu_model_evidence=str(HERE/'CPU_CHECK.json'),model_retested=False,reason='Only canonical experiment name and deployment were added; actual model code is byte-identical',
    stages=stages,smoke50_isolated=True,manifest=str(manifest),gpu_started=False,
    source_sha256={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in HERE.glob('*.py')})
(HERE/'CONFIG_IOQ_READY.json').write_text(json.dumps(result,indent=2)+'\n')
print(json.dumps(result,indent=2))
