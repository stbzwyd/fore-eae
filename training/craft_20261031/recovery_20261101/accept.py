"""Assemble a new source-pinned acceptance record without rewriting old proof."""
import datetime
import hashlib
import json
from pathlib import Path

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]

def main():
    old=json.loads((HERE.parent/'CPU_ACCEPTANCE.json').read_text())
    sources=dict(old['source_sha256'])
    for name,digest in sources.items():
        assert hashlib.sha256((ROOT/name).read_bytes()).hexdigest()==digest,name
    model=json.loads((HERE/'CPU_MEMORY_attempt4.json').read_text())
    serial=json.loads((HERE/'CPU_SERIAL_attempt2.json').read_text())
    staged=json.loads((HERE/'CPU_STAGED_attempt1.json').read_text())
    memory=json.loads((HERE/'COMPILE_STAGED_attempt1.json').read_text())
    assert model['status']=='PASS' and serial['status']=='PASS' and staged['status']=='PASS'
    assert memory['status']=='COMPILED' and len(memory['components'])==4
    estimate=max(c['total_GiB'] for c in memory['components'])
    assert estimate < 80, 'Compiler estimate still exceeds measured 80 GiB card'
    for p in [ROOT/'training/loss_variants/craft_memory_20261101.py',
              ROOT/'training/loss_variants/craft_serial_grad_20261101.py',*HERE.glob('*.py')]:
        sources[str(p.relative_to(ROOT))]=hashlib.sha256(p.read_bytes()).hexdigest()
    for name in ['craft_staged_train_20261101.py','craft_progress_20261101.py']:
        p=ROOT/'training/loss_variants'/name
        sources[str(p.relative_to(ROOT))]=hashlib.sha256(p.read_bytes()).hexdigest()
    contracts=[]
    for item in old['contracts']:
        item=dict(item)
        if item['id'] in [1,2,3,4,8]:
            item.update(evidence='CPU_MEMORY_attempt4.json',rerun_on_optimized_model=True)
        else:
            item.update(evidence='../'+item['evidence'],
                        reused_unchanged_source=True,source_sha_reverified=True)
        contracts.append(item)
    proof=dict(status='PASS',utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),contracts=contracts,
        source_sha256=sources,adam_ema_equivalence='CPU_SERIAL_attempt2.json',
        staged_update_equivalence='CPU_STAGED_attempt1.json',
        compiler_estimate_GiB=estimate,compiler_evidence='COMPILE_STAGED_attempt1.json',
        original_source_proof='../CPU_ACCEPTANCE.json',
        notes=['All eight contracts covered; data/transforms/legacy evidence reused only after exact SHA verification.',
               'Full loss, gradients and one Adam/EMA update compared; nonzero action gates in CPU fixture only.',
               'Batch8/64, K16, objectives, weights, noise and initialization unchanged.',
               'Single GPU: gradients on GPU, Adam/EMA offloaded to CPU; eight GPUs: serial objective gradients with GPU FSDP optimizer.',
               'No GPU smoke or training PASS is implied by this CPU/compile record.'])
    with (HERE/'CPU_ACCEPTANCE.json').open('x') as f:json.dump(proof,f,indent=2)
    print(json.dumps(dict(status='PASS',contracts=8,compiler_estimate_GiB=estimate)))

if __name__=='__main__':main()
