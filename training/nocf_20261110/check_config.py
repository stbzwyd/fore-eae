"""Light CPU acceptance: exact recipe diff and zero-CF source guard."""
import os
os.environ['CUDA_VISIBLE_DEVICES']='';os.environ['JAX_PLATFORMS']='cpu'
import dataclasses
import datetime as dt
import hashlib
import json
from pathlib import Path
import socket
import launch


def flat(value,prefix=''):
    if isinstance(value,dict):
        out={}
        for k,v in value.items():out.update(flat(v,prefix+'.'+k if prefix else k))
        return out
    return {prefix:repr(value)}


def main():
    c=launch.c;bound=c.h20_bootstrap() if socket.gethostname().startswith('dsw-') else None
    checkpoint_root=c.SHARED/'checkpoints' if bound else launch.ROOT/'checkpoints'
    differences=[]
    for name,job in launch.JOBS.items():
        reference='small8_20261109_'+('plain' if job['arm']=='plain' else 'bn')+'_s43'
        for stage in ('s1','main'):
            a=launch.configure(name,stage,fsdp_devices=4,checkpoint_root=checkpoint_root)
            b=c.configure(reference,stage,fsdp_devices=4,checkpoint_root=checkpoint_root)
            fa,fb=flat(dataclasses.asdict(a)),flat(dataclasses.asdict(b))
            diff={k:{'reference_s43':fb.get(k),'nocf_s42':fa.get(k)} for k in fa|fb if fa.get(k)!=fb.get(k)}
            allowed={'exp_name','seed','weight_loader.seed'}|({'weight_loader.params_path'} if stage=='main' else set())
            if set(diff)-allowed:raise AssertionError(diff)
            assert a.seed==42 and a.batch_size==64 and a.fsdp_devices==4
            assert a.num_train_steps==(1000 if stage=='s1' else 9000)
            assert a.model.craft_fm_only and a.ema_decay==.99 and not a.resume
            assert all(getattr(a.model,k)==0 for k in ('ck_nce_w','ck_progress_w','ck_done_w','ck_pc_w'))
            differences.append(dict(name=name,stage=stage,reference=reference,differences=diff,
                data_difference={'cf_fraction':[.25,0.0],'cf_demos':['old small8 pack',None]},
                explanation='Seed43->42 is explicitly authorized; same stage schedule, base source, optimizer and FM model.'))
    launch.c.native_launcher().install_data_adapter()
    import zero_cf_data as z
    assert not z.source_is_cf({'index':123}) and z.source_is_cf({'index':123,'cf_check':{}})
    assert z.source_is_cf({'index':-1})
    os.environ.pop('EAE_CF_DEMOS',None);z.install()
    os.environ['EAE_CF_DEMOS']='must-not-fall-back'
    try:z.dl.create_torch_dataset(None,None,None)
    except RuntimeError:pass
    else:raise AssertionError('CF env was not rejected')
    os.environ.pop('EAE_CF_DEMOS')
    record=dict(status='PASS',utc=dt.datetime.now(dt.timezone.utc).isoformat(),host=socket.gethostname(),
        checks=['four stage configs exactly match reference except explicit name/seed/initialization path','zero-CF raw source guard rejects CF markers and environment fallback'],
        diffs=differences,actual_first200_status='PENDING_REAL_TRAINING',
        source_sha256={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in launch.HERE.glob('*.py')})
    (launch.HERE/'CPU_CONFIG_ACCEPTANCE.json').write_text(json.dumps(record,indent=2)+'\n');print(json.dumps(record,indent=2))

if __name__=='__main__':main()
