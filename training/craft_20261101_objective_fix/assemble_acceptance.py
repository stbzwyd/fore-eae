"""Assemble source-pinned CPU proof for the new, deliberately changed objective."""
import datetime
import hashlib
import json
from pathlib import Path

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]


def read(p):
    return json.loads(p.read_text())


def main():
    original=read(HERE.parent/'craft_20261031/CPU_ACCEPTANCE.json')
    memory=read(HERE.parent/'craft_20261031/recovery_20261101/CPU_ACCEPTANCE.json')
    sources=dict(memory['source_sha256'])
    for name,digest in sources.items():
        assert hashlib.sha256((ROOT/name).read_bytes()).hexdigest()==digest,name
    model=read(HERE/'CPU_MODEL_attempt1.json')
    serial=read(HERE/'CPU_SERIAL_attempt1.json')
    staged=read(HERE/'CPU_STAGED_attempt1.json')
    helper=read(ROOT/'docs/research_20261101/CRAFT_SCORING_REPAIR_CPU.json')
    direction=read(ROOT/'docs/research_20261101/CRAFT_SCORING_DIRECTION_CPU.json')
    static=read(HERE/'STATIC_ACCEPTANCE.json')
    assert all(r['status']=='PASS' for r in [model,serial,staged,helper,direction])
    assert static['status']=='PASS_STATIC_PREPARATION_ONLY'
    for name,digest in static['source_sha256'].items():
        assert hashlib.sha256((HERE/name).read_bytes()).hexdigest()==digest,name
    assert set(model['contracts'])=={1,2,3,4,8}
    for p in [*HERE.glob('*.py'),ROOT/'training/loss_variants/craft_scoring_repair_20261101.py',
              ROOT/'docs/research_20261101/validate_craft_scoring_repair.py',
              ROOT/'docs/research_20261101/validate_craft_scoring_direction.py']:
        sources[str(p.relative_to(ROOT))]=hashlib.sha256(p.read_bytes()).hexdigest()
    contracts=[]
    for old in original['contracts']:
        item=dict(old)
        if item['id'] in model['contracts']:
            item.update(evidence='CPU_MODEL_attempt1.json',rerun_on_new_objective_model=True)
        else:
            item.update(evidence='../craft_20261031/'+item['evidence'],
                        reused_unchanged_source=True,source_sha_reverified=True)
        contracts.append(item)
    result=dict(status='PASS',utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
        contracts=contracts,source_sha256=sources,
        objective_version='obj14_stepmask_20261101',
        changed_objective=True,preserves_original_32d_fm=True,
        scalar_support_contracts='../../docs/research_20261101/CRAFT_SCORING_REPAIR_CPU.json',
        scalar_direction_contracts='../../docs/research_20261101/CRAFT_SCORING_DIRECTION_CPU.json',
        adam_ema_equivalence='CPU_SERIAL_attempt1.json',
        staged_update_equivalence='CPU_STAGED_attempt1.json',
        notes=['Contracts 1/2/3/4/8 rerun on real small Gemma with 32D outputs and nonzero action gates in CPU fixture only.',
               'Contracts 5/6/7 reused after original protected and adapter source SHA verification.',
               'Auxiliary objective intentionally differs from old 32D/unmasked objective; no old-new auxiliary equivalence claim.',
               'New native/serial/staged paths agree on one Adam/EMA update.',
               'Scalar direction check is not evidence of combined-network or rollout improvement.',
               'No GPU smoke PASS, memory-fit guarantee, or scientific conclusion is implied.'])
    with (HERE/'CPU_ACCEPTANCE.json').open('x') as f:json.dump(result,f,indent=2);f.write('\n')
    print(json.dumps(dict(status='PASS',contracts=len(contracts),sources=len(sources),changed_objective=True)))


if __name__=='__main__':main()
