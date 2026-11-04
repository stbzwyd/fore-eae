"""Light CPU checks of runnable recipes and pure-FM forwards, no GPU allocation."""
import dataclasses
import datetime
import inspect
import json
import os
from pathlib import Path
import re
from types import SimpleNamespace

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
    if isinstance(x, Path):
        return str(x)
    if isinstance(x, (str, int, float, bool)) or x is None:
        return x
    if hasattr(x, '__dict__'):
        return dict(type=type(x).__module__+'.'+type(x).__qualname__, attrs=plain(vars(x)))
    return re.sub(r'0x[0-9a-fA-F]+', '<address>', repr(x))


def differences(a, b, path=''):
    if isinstance(a, dict) and isinstance(b, dict):
        return [r for k in sorted(set(a)|set(b)) for r in differences(
            a.get(k), b.get(k), path+'.'+k if path else k)]
    return [] if a == b else [dict(field=path, plain=a, bottleneck=b)]


def forward_checks():
    import jax
    import jax.numpy as jnp
    import numpy as np
    import scale_model as model
    from craft_model_20261031 import CraftPi0
    # Fake neural operations isolate the REAL compute_loss methods' scheduling
    # and reduction. ck labels are populated, and any auxiliary call fails.
    calls = []
    def fail(*a, **kw):
        raise AssertionError('An auxiliary/check branch ran')
    def prefix(obs):
        calls.append('prefix')
        return jnp.ones((2, 7, 32)), jnp.ones((2, 7), bool), jnp.zeros(7, bool)
    def suffix(obs, x, t):
        calls.append(('suffix', tuple(x.shape)))
        return x, jnp.ones((2, 50), bool), jnp.ones(50, bool), t
    def llm(tokens, **kw):
        calls.append(('llm_lengths', [x.shape[1] for x in tokens]))
        return (None, tokens[1]), None
    fake = SimpleNamespace(action_horizon=50, embed_prefix=prefix, embed_suffix=suffix,
        PaliGemma=SimpleNamespace(llm=llm), action_out_proj=lambda x:x,
        ck_queries=4, _ck_loss=fail, _fs_loss=fail, _auxiliary=fail)
    obs = SimpleNamespace(ck_labels=jnp.ones((2, 3)), craft_valid=jnp.ones(2))
    old_preprocess = model.preprocess
    preprocess_keys = []
    model.preprocess = lambda o, rng, train: (preprocess_keys.append(np.array(jax.random.key_data(rng))) or o)
    rng = jax.random.key(42)
    actions = jnp.arange(2*50*32, dtype=jnp.float32).reshape(2,50,32)/1000
    try:
        out, metrics = model.PlainFMPi0.compute_loss_and_metrics(fake, rng, obs, actions, train=True)
        obs.ck_labels = jnp.zeros((2, 3))
        again, _ = model.PlainFMPi0.compute_loss_and_metrics(fake, rng, obs, actions, train=True)
    finally:
        model.preprocess = old_preprocess
    craft_keys = []
    def prepare(observation, prng, train):
        craft_keys.append(np.array(jax.random.key_data(prng)))
        return observation, None, None, None
    craft = SimpleNamespace(_prepare=prepare, _velocity=lambda o,s,k,x,t,p:x,
        craft_config=SimpleNamespace(craft_fm_only=True), _auxiliary=fail)
    matched, cm = CraftPi0.compute_loss_and_metrics(craft, rng, obs, actions, train=True)
    np.testing.assert_array_equal(np.asarray(out), np.asarray(again))
    np.testing.assert_array_equal(np.asarray(out), np.asarray(matched))
    np.testing.assert_array_equal(preprocess_keys[0], craft_keys[0])
    assert set(metrics) == set(cm) == {'fm_loss'}
    assert ('llm_lengths', [7, 50]) in calls
    assert ('suffix', (2, 50, 32)) in calls
    sig = inspect.signature(model.pi0.Pi0.embed_suffix)
    assert sig.parameters['ck_queries'].default is False
    assert sig.parameters['fs_queries'].default is False
    # Candidate sampling returns plain samples and neutral metadata without ck.
    sample_calls = []
    def sample(rng, observation, *, noise, num_steps):
        sample_calls.append((noise.shape, num_steps))
        return noise+1
    noise=jnp.zeros((2, 3, 50, 32))
    sampled, scores = model.PlainFMPi0.sample_and_check(SimpleNamespace(sample_actions=sample),
        {'state': jnp.zeros((2, 32))}, noise)
    np.testing.assert_array_equal(np.asarray(sampled), np.asarray(noise+1))
    assert scores.shape == (2, 3, 3) and np.asarray(scores).sum() == 0
    return dict(status='PASS', real_methods_executed=['PlainFMPi0.compute_loss_and_metrics',
        'CraftPi0.compute_loss_and_metrics', 'PlainFMPi0.sample_and_check'],
        neural_operations='tiny deterministic stubs; no 3B model allocation',
        checks=['populated check labels never execute check/auxiliary branch',
                'ordinary prefix7 + action50, no appended check/query suffix',
                'identical RNG, time, noise, preprocessing key and FM32D reduction',
                'changing check labels does not change loss',
                'candidate sampling uses ordinary actions and zero check metadata'],
        fm_loss=float(metrics['fm_loss']), exact_loss_diff=float(jnp.max(jnp.abs(out-matched))))


def main():
    configs = {arm:{stage:launch.configure(arm, stage) for stage in ('s1','main')}
               for arm in launch.NAMES}
    deltas = {}
    for stage in ('s1','main'):
        a,b = configs['fm'][stage], configs['bottleneck'][stage]
        delta = differences(plain(a),plain(b))
        allowed={'model.scale_interface','exp_name','weight_loader.base_init',
                 'weight_loader.seed','weight_loader.query_mean_path'}
        if stage=='main': allowed.add('weight_loader.params_path')
        assert {r['field'] for r in delta} <= allowed, delta
        deltas[stage]=delta
        for c in (a,b):
            assert c.model.craft_fm_only and c.model.ck_queries == 4
            assert c.model.craft_skill_queries == c.model.craft_state_queries == 32
            assert c.model.action_dim == 32 and c.model.action_horizon == 50
            assert all(getattr(c.model,k)==0 for k in ['ck_nce_w','ck_progress_w','ck_done_w','ck_pc_w'])
            assert c.seed==42 and c.batch_size==64 and c.ema_decay==.99
            assert c.num_train_steps==(1000 if stage=='s1' else 9000)
            assert c.lr_schedule.warmup_steps==200 and c.lr_schedule.peak_lr==2.5e-5
            assert c.lr_schedule.decay_steps==(1000 if stage=='s1' else 9000)
            assert c.lr_schedule.decay_lr==(2.5e-5 if stage=='s1' else 1e-6)
    assert configs['fm']['s1'].weight_loader.params_path==configs['bottleneck']['s1'].weight_loader.params_path
    assert '/30000/params' in configs['fm']['s1'].weight_loader.params_path
    saves=[]
    dummy=SimpleNamespace(_checkpoints=SimpleNamespace(save_state=lambda m,s,d,n:saves.append(n)))
    launch.install_save_schedule(dummy,'main')
    for count in [4000,7999,9000]:
        dummy._checkpoints.save_state(None,SimpleNamespace(step=count),None,count-1)
    assert saves==[4000,9000], saves
    forward=forward_checks()
    from scale_data import balanced_frames, MOTION_NUMERATOR, MOTION_DENOMINATOR
    import numpy as np
    sampled=balanced_frames([dict(lo=0,hi=900,is_motion_pair=False),
                             dict(lo=900,hi=950,is_motion_pair=True)])
    assert set(sampled)==set(range(950))
    assert int((sampled>=900).sum())*MOTION_DENOMINATOR==len(sampled)*MOTION_NUMERATOR
    prefix=sampled[:2713]
    assert abs(float((prefix>=900).mean())-8845/82800)<1/len(prefix)
    manifest=json.loads(launch.MANIFEST.read_text())
    assert manifest['cf_fraction']==.25 and manifest['standard_fraction']==.75
    receipt=dict(status='PASS',utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
        cpu_only=True,gpu_started=False,data_status=manifest['status'],config_diffs=deltas,
        forward=forward,checkpoints_actual_updates=dict(s1=[1000],main=saves,total=[5000,10000]),
        primary_comparison_total_steps=10000,optimizer_reset='both load params-only at S1→main',
        motion_sampling=dict(target=8845/82800,tested_frames=len(sampled),
            exact_full_cycle=True,max_partial_cycle_fraction_error='1/partial_cycle_length',
            original_frames_all_covered=True,rgb_copied=False),
        checks=['same B0/30000 body initialization','same data wrapper and caption distribution',
                'same optimizer, LR, schedule, batch, EMA and total updates',
                'new baseline is pure FM; no historical check-trained baseline substituted'])
    (launch.HERE/'CPU_CONFIG_CHECK.json').write_text(json.dumps(receipt,indent=2)+'\n')
    plan=dict(status='CPU_PREPARED_DATA_PENDING',names=launch.NAMES,
        configs={a:{s:plain(c) for s,c in stages.items()} for a,stages in configs.items()},
        data_manifest=str(launch.MANIFEST),primary_total_steps=10000,
        intermediate_total_steps=5000,intermediate_use='progress/recovery only, not checkpoint selection')
    (launch.HERE/'PLAN.json').write_text(json.dumps(plan,indent=2)+'\n')
    print(json.dumps(receipt,indent=2))


if __name__=='__main__':
    main()
