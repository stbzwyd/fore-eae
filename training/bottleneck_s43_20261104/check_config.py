"""CPU-only complete dataclass recipe comparison; no model or data allocation."""
import dataclasses
import datetime
import json
import os
from pathlib import Path
import re

os.environ['CUDA_VISIBLE_DEVICES'] = ''
os.environ['JAX_PLATFORMS'] = 'cpu'
import launch


def plain(x):
    if dataclasses.is_dataclass(x):
        return {f.name: plain(getattr(x, f.name)) for f in dataclasses.fields(x)}
    if isinstance(x, dict):
        return {str(k): plain(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [plain(v) for v in x]
    if isinstance(x, (str, int, float, bool)) or x is None:
        return x
    if isinstance(x, Path):
        return str(x)
    if hasattr(x, '__dict__'):
        return dict(type=type(x).__module__+'.'+type(x).__qualname__, attrs=plain(vars(x)))
    return re.sub(r'0x[0-9a-fA-F]+', '<address>', repr(x))


def differences(a, b, path=''):
    if isinstance(a, dict) and isinstance(b, dict):
        rows = []
        for k in sorted(set(a)|set(b)):
            rows.extend(differences(a.get(k), b.get(k), path+'.'+k if path else k))
        return rows
    return [] if a == b else [dict(field=path, s42=a, s43=b)]


def main():
    # Build the precise s42 recipes used in production: its control was stopped
    # at4000 by craft_tuning, while keeping the9000-step cosine schedule.
    old_native = launch.previous.build_launcher()
    old = {s: old_native.configure(s) for s in ['s1', 'control']}
    old['control'] = dataclasses.replace(old['control'], num_train_steps=4000)
    native = launch.build_launcher()
    new = {s: native.configure(s) for s in ['s1', 'control']}
    diffs = {s: differences(plain(old[s]), plain(new[s])) for s in new}
    for stage, rows in diffs.items():
        allowed = {'seed', 'weight_loader.seed', 'exp_name'}
        if stage == 'control':
            allowed.add('weight_loader.params_path')
        assert {r['field'] for r in rows} == allowed, (stage, rows)
    for stage, cfg in new.items():
        assert cfg.seed == cfg.weight_loader.seed == 43 and cfg.batch_size == 64 and cfg.fsdp_devices == 8
        assert cfg.ema_decay == .99 and cfg.model.craft_fm_only
        assert cfg.lr_schedule.warmup_steps == 200 and cfg.lr_schedule.peak_lr == 2.5e-5
        assert cfg.num_train_steps == (1000 if stage == 's1' else 4000)
        assert cfg.lr_schedule.decay_steps == (1000 if stage == 's1' else 9000)
        assert cfg.lr_schedule.decay_lr == (2.5e-5 if stage == 's1' else 1e-6)
        assert plain(cfg) == plain(native.configure(stage, smoke=20))
    portable = launch.build_launcher(fsdp_devices=4)
    four = {s: differences(plain(new[s]), plain(portable.configure(s))) for s in new}
    assert all(r == [dict(field='fsdp_devices', s42=8, s43=4)] for r in four.values())
    stamp = datetime.datetime.now(datetime.timezone.utc).isoformat()
    receipt = dict(status='PASS', utc=stamp, cpu_only=True, diffs=diffs,
        hardware_option_4gpu_diff=four,
        checks=['complete config diff: seed/name/independent S1 path only',
                'control stops4000 with decay9000', 'batch64 EMA.99 FM-only unchanged',
                '20-step smoke keeps the formal model/data/FSDP recipe',
                'optional4-GPU setting changes only fsdp_devices'])
    (launch.HERE/'RECIPE_DIFF.json').write_text(json.dumps(receipt, indent=2)+'\n')
    plan = dict(status='PREPARED_NOT_STARTED', utc=stamp,
        authorization='claude-bottleneck-s43-20261104',
        stages={s: plain(c) for s,c in new.items()},
        data=dict(cf_demos=str(native.CF), cf_fraction=.25,
                  steps_dir=str(launch.ROOT/'eval/step_annotations/clean50'),
                  lowdim=str(launch.ROOT/'features/siglip_base_meanpool/lowdim.npz')),
        sequence=['wait for current AUX03 queue to exit', '8-GPU S1 smoke20',
                  'independent S1 seed43 1000', 'control seed43 4000, LR decay9000'],
        latest_H20_decision='claude-e1-h20-20261104; requires portable host/path wrapper before H20 use')
    (launch.HERE/'PLAN.json').write_text(json.dumps(plan, indent=2)+'\n')
    print(json.dumps(receipt, indent=2))


if __name__ == '__main__':
    main()
