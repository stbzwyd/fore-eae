"""Targeted queue routing/priority checks; never allocates a GPU."""
import importlib.util
import json
from pathlib import Path
import tempfile
import hashlib

HERE=Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location('a100_pilot_check',HERE/'a100_queue.py')
q=importlib.util.module_from_spec(spec);spec.loader.exec_module(q)


def main():
    checks=[]
    cfg=json.loads((HERE/'A100_INSPECT_P.json').read_text())
    assert cfg['batch_size']==64 and cfg['fsdp_devices']==4 and cfg['seed']==42
    assert cfg['craft_fm_only'] and not any(cfg['check_losses'].values())
    assert cfg['num_train_steps']==1000 and cfg['model_class']=='ScaleModelConfig'
    bound=json.loads((HERE/'A100_BINDINGS.json').read_text())
    assert all(Path(p).exists() for p in bound.values())
    source=Path(bound['cf_demos'])/'segments.json'
    expected=json.loads((HERE/'deployment_h20/READY_CHECK.json').read_text())['cf_segments_sha256']
    assert hashlib.sha256(source.read_bytes()).hexdigest()==expected
    checks.append('Real CPU P config matches seed/batch/FM-only; A100 inputs exist and CF hash equals H20/bn42')
    main=json.loads((HERE/'A100_INSPECT_P_MAIN.json').read_text())
    assert main['fsdp_devices']==8 and main['num_train_steps']==4000 and main['lr_schedule']['decay_steps']==9000
    assert main['batch_size']==cfg['batch_size']==64 and main['seed']==cfg['seed']==42
    checks.append('Real 8-card main config retains 4000 updates of the 9000-step LR schedule and identical global batch/seed')
    with tempfile.TemporaryDirectory(prefix='a100_cpu_',dir=HERE) as tmp:
        oldroot=q.ROOT;q.ROOT=Path(tmp);q.ASSIGNMENT=Path(tmp)/'assignment.json'
        assert not q.assigned('p')
        q.q.atomic(q.ASSIGNMENT,dict(status='ASSIGNED',arms=['p'],host=q.HOST,remote_pause_verified=False))
        assert not q.assigned('p')
        q.q.atomic(q.ASSIGNMENT,dict(status='ASSIGNED',arms=['p'],host=q.HOST,remote_pause_verified=True))
        assert q.assigned('p') and not q.assigned('c')
        checks.append('GPU work requires verified external assignment; unassigned arms cannot start')
        scale=q.ROOT/'training/scaleup_20261104';scale.mkdir(parents=True)
        cf=q.ROOT/'cf';cf.mkdir();q.q.atomic(scale/'DATA_MANIFEST.json',dict(cf_demos=str(cf)))
        assert not q.scale_priority()
        q.q.atomic(cf/'DATA_READY.json',dict(status='READY',cf_path=str(cf)))
        assert q.scale_priority()
        (scale/'runtime').mkdir();q.q.atomic(scale/'runtime/EVAL_READY.json',dict(status='EVAL_READY'))
        assert not q.scale_priority()
        checks.append('Expanded data-ready has priority at each new stage; incomplete data does not block pilots')
        q.NODE=q.ROOT/'node';q.CURRENT.update(arm='p',stage='s1',total=1000)
        q.state('ADOPTING',arm='p',stage='s1',child={})
        assert json.loads((q.NODE/'CURRENT.json').read_text())['arm']=='p'
        checks.append('Live state merges stage fields safely and never calls CPU waiting training')
        q.ROOT=oldroot
    result=dict(status='PASS',checks=checks,gpu_started=False,cf_segments_sha256=expected)
    (HERE/'A100_CPU_CHECK.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result))


if __name__=='__main__':main()
