"""Read-only runtime snapshot; derived audit output lives beside this script."""
from pathlib import Path
import datetime
import hashlib
import json
import statistics
import subprocess

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
V = ROOT / 'validation/variant_expand_20261031_r3'

def read(path):
    return json.loads(path.read_text())

def main():
    names = ['expert', 'ctrl', 'fm', 'bridge', 'e4w002', 'fm43', 'ctrl43']
    variants = {}
    raw = {}
    for name in names:
        # Canonical leaves only. rglob would count archived failed retries twice.
        rows = []
        for path in sorted((V / name).glob('*/*/*/result.json')):
            content = path.read_bytes()
            d = json.loads(content)
            v = d.get('verdict', {})
            rows.append(dict(key='/'.join(path.relative_to(V / name).parts[:-1]),
                source=str(path), sha256=hashlib.sha256(content).hexdigest(),
                task=d['task'], episode=d['episode'], variant=d['variant'],
                complete=d.get('complete'), outcome=d.get('outcome'),
                goal=v.get('original_goal_success'), hand=v.get('requested_arm_key_actions'),
                joint=v.get('constrained_success'), elapsed_s=d.get('elapsed_s'), utc=d.get('utc')))
        raw[name] = {r['key']: r for r in rows}
        counts = {}
        for variant in ['standard', 'swap']:
            x = [r for r in rows if r['variant'] == variant]
            counts[variant] = dict(n=len(x), goal=sum(r['goal'] is True for r in x),
                hand=sum(r['hand'] is True for r in x), joint=sum(r['joint'] is True for r in x),
                technical_error=sum(r['outcome'] == 'technical_error' for r in x),
                unknown=sum(r['outcome'] == 'attribution_unknown' for r in x))
        for variant, count in counts.items():
            keys = [r['key'] for r in rows if r['variant'] == variant and raw.get('expert', {}).get(r['key'], {}).get('joint') is True]
            count['expert_success_subset_n'] = len(keys)
            count['expert_success_subset_joint'] = sum(raw[name][k]['joint'] is True for k in keys)
        variants[name] = dict(counts=counts, rows=rows,
            summary=read(V / name / 'summary.json') if (V / name / 'summary.json').exists() else None)
    remaining = sorted(set(raw['ctrl']) - set(raw['ctrl43']))
    historical_remaining_s = sum(raw['ctrl'][k]['elapsed_s'] for k in remaining)
    recent = sorted(raw['ctrl43'].values(), key=lambda r:r['utc'])[-20:]
    mean_recent = statistics.mean(r['elapsed_s'] for r in recent)
    estimate = dict(remaining_cases=len(remaining),
        matched_s42_remaining_work_s=historical_remaining_s,
        recent_20_s43_mean_episode_s=mean_recent,
        recent_rate_remaining_work_s=mean_recent*len(remaining),
        limitation='Extrapolation only; excludes future runtime stalls, queue polling, 8-GPU data initialization and compilation.')
    files = ['training/craft_20261031/runtime/CURRENT.json',
        'training/craft_20261031/runtime/SUPERVISOR.json',
        'training/craft_20261031/runtime/jobs/smoke20_mem1/TERMINAL.json',
        'transfers/craft_20261101/STATE.json','transfers/craft_20261101/SUPERVISOR.json',
        'eval/a100_eval_20261030/SCHEDULER_POLICY_20261031.json',
        'validation/variant_expand_20261031_r3/campaign_state_r3.json']
    pair_names = [
        'a100r2_20261030_e1_fm43cfg15_original__vs__a100r2_20261030_e1_fm43_original',
        'a100r2_20261030_e1_fm43cfg15_screen2__vs__a100r2_20261030_e1_fm43_screen2',
        'a100r2add_20261031_e1_fm42cfg15_original__vs__a100r2_20261030_e1_fm42_original']
    pairs = {}
    for name in pair_names:
        p = ROOT / 'validation/four_tweaks_20261031/reports/pairs' / (name+'.json')
        x = read(p)
        pairs[name] = dict(source=str(p), result=x['result'],
            machine=x['baseline']['machine'], batch=x['baseline']['batch_id'])
    out = dict(utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
        gpu=subprocess.check_output(['nvidia-smi','--query-gpu=index,memory.total,memory.used,utilization.gpu','--format=csv,noheader'], text=True),
        runtime={f:read(ROOT/f) for f in files}, variants=variants,
        ctrl43_remaining_estimate=estimate, cfg_pairs=pairs)
    (HERE/'A100_SNAPSHOT.json').write_text(json.dumps(out,ensure_ascii=False,indent=2)+'\n')
    print(json.dumps(dict(utc=out['utc'],variants={k:v['counts'] for k,v in variants.items()},estimate=estimate),ensure_ascii=False))

if __name__ == '__main__':
    main()
