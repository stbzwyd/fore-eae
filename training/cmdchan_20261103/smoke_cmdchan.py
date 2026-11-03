"""CPU smoke for cmdchan (no GPU, no writes outside --out).

A: tiny pi05 (dummy gemma): zero-init channel == base bit for bit (sample_actions, sample_and_check, and
   training fit == native fm_loss); gradients only reach cmdchan/*; a non-zero channel changes actions.
C (GPU): real FM42 params, one real CF observation: zero-init cmdchan == native FM42 bit for bit
   through the server's jitted sample_and_check.
B: real FM42 data pipeline: frame plan stats, branch / preserve / base items through the full transforms,
   same-start pair at k=0 (identical image and state, different prompt and actions).
"""
import json
import os
from pathlib import Path
import sys
import time

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(ROOT/'training'))
import eae_config
eae_config.prepare_imports()
if os.environ.get('CMDCHAN_LEROBOT_HOME'):  # H20 base data root, as cmdchan_launch.py --lerobot-home/--dataset-cache
    os.environ['HF_LEROBOT_HOME'] = os.environ['CMDCHAN_LEROBOT_HOME']
    os.environ['HF_DATASETS_CACHE'] = os.environ['CMDCHAN_DATASET_CACHE']

import flax.nnx as nnx
import jax
import jax.numpy as jnp
import numpy as np

from openpi.models import pi0_config
import cmdchan_model as cm

report = {}


def part_a():
    common = dict(pi05=True, paligemma_variant='dummy', action_expert_variant='dummy', ck_queries=4,
                  ck_counterfactual_prompt=False)
    cfg = cm.CmdChanPi0Config(**common)
    model = cfg.create(jax.random.key(1))
    pure = nnx.state(model).to_pure_dict()
    base = pi0_config.Pi0Config(**common).load({k: v for k, v in pure.items() if k != 'cmdchan'})
    obs = cfg.fake_obs(2)
    obs = obs.replace(state=jax.random.normal(jax.random.key(2), obs.state.shape),
                      cmdchan_w=jnp.array([1., 0.]))
    noise = jax.random.normal(jax.random.key(3), (2, 3, cfg.action_horizon, cfg.action_dim))
    a_cc, c_cc = model.sample_and_check(obs, noise)
    a_b, c_b = base.sample_and_check(cm.native(obs), noise)
    s_cc = model.sample_actions(None, obs, noise=noise[:, 0])
    s_b = base.sample_actions(None, cm.native(obs), noise=noise[:, 0])
    report['A_identity_sample_and_check'] = bool(np.array_equal(a_cc, a_b) and np.array_equal(c_cc, c_b))
    report['A_identity_sample_actions'] = bool(np.array_equal(s_cc, s_b))
    actions = jax.random.normal(jax.random.key(4), (2, cfg.action_horizon, cfg.action_dim))
    rng = jax.random.key(5)
    loss, metrics = model.compute_loss_and_metrics(rng, obs, actions, train=True)
    full, _ = model.compute_loss_and_metrics(rng, obs.replace(cmdchan_w=jnp.ones(2)), actions, train=False)
    # native loss without check labels = pure FM loss (fake_obs carries ck_labels, which add the check aux)
    native_loss = base.compute_loss(rng, cm.native(obs).replace(ck_labels=None), actions)
    report['A_fit_equals_native_fm'] = float(jnp.max(jnp.abs(full-native_loss)))
    report['A_preserve_loss_at_init'] = float(jnp.abs(loss[1]).max())
    trainable = nnx.All(nnx.Param, cm.nnx_utils.PathRegex('cmdchan/.*'))

    def loss_fn(m):
        return jnp.mean(m.compute_loss(rng, obs, actions, train=True))
    grads = nnx.grad(loss_fn, argnums=nnx.DiffState(0, trainable))(model)
    flat = jax.tree_util.tree_flatten_with_path(grads.to_pure_dict())[0]
    keys = ['/'.join(str(getattr(p, 'key', p)) for p in path) for path, _ in flat]
    report['A_grad_leaves'] = len(keys)
    report['A_grad_only_cmdchan'] = all(k.startswith('cmdchan/') for k in keys)
    report['A_grad_out_kernel_norm'] = float(np.linalg.norm(np.asarray(grads.to_pure_dict()['cmdchan']['out']['kernel'])))
    n_params = sum(int(np.prod(v.shape)) for v in jax.tree.leaves(nnx.state(model.cmdchan, nnx.Param)))
    report['A_channel_params'] = n_params
    model.cmdchan.out.kernel.value = .05*jax.random.normal(jax.random.key(6), model.cmdchan.out.kernel.value.shape)
    moved = model.sample_actions(None, obs, noise=noise[:, 0])
    report['A_nonzero_channel_moves_actions'] = float(jnp.mean(jnp.abs(moved-s_b)))
    loss2, m2 = model.compute_loss_and_metrics(rng, obs, actions, train=True)
    report['A_metrics_after_perturb'] = {k: float(v) for k, v in m2.items()}


CF = ROOT/'training/cf_demos/dev8_ep0_29_plus_motion_collection_v2_20261026T071319Z'


def pipeline(cf, base_init=True):
    """FM42 recipe config (cmdchan model) and the full mixed dataset, as the train launcher builds them."""
    from openpi.training import data_loader as dl
    import cmdchan_data
    os.environ.update(EAE_CF_DEMOS=str(cf), EAE_CF_FRACTION='.75',
                      EAE_STEPS_DIR=str(ROOT/'eval/step_annotations/clean50'),
                      EAE_LOWDIM=str(ROOT/'features/siglip_base_meanpool/lowdim.npz'))
    os.environ.pop('EAE_CF_EPISODES', None)
    cmdchan_data.install_data_adapter(); cm.install_observation_adapter()
    native, config = eae_config.build_config(variant='check', exp_name='cmdchan_smoke', fsdp_devices=1,
                                             overrides=dict(ck_counterfactual_prompt=False, ck_pc_w=0.0))
    config = cm.add_cmdchan_to_train_config(config, base_init=base_init)
    data_config = config.data.create(config.assets_dirs, config.model)
    raw = dl.create_torch_dataset(data_config, config.model.action_horizon, config.model)
    return native, config, raw, dl.transform_dataset(raw, data_config, model_config=config.model)


def part_b(cf=CF):
    _, config, raw, ds = pipeline(cf)
    extra = raw._extra
    report['B_plan'] = extra.plan_stats
    report['B_lengths'] = dict(base=len(raw._base), extra=len(extra), mixture=len(raw))
    n = len(raw._base)
    picks = dict(base=0, branch=n, cf_preserve=n+len(extra)-1)
    items = {}
    for name, i in picks.items():
        t = time.time(); items[name] = ds[i]
        report[f'B_{name}'] = dict(w=float(items[name]['cmdchan_w']), seconds=round(time.time()-t, 2),
                                   actions=list(items[name]['actions'].shape),
                                   images=sorted(items[name]['image']))
    # same-start pair at k=0: true variant and one sibling
    segs = extra._segments
    groups = {}
    for i, s in enumerate(segs):
        groups.setdefault(s['group'], []).append(i)
    g = next(ids for ids in groups.values() if len(ids) > 1)
    a, b = segs[g[0]], segs[g[1]]
    pos = {int(f): j for j, f in enumerate(extra._frames)}
    ia, ib = n+pos[a['lo']], n+pos[b['lo']]
    xa, xb = ds[ia], ds[ib]
    report['B_pair'] = dict(captions=[a['caption'], b['caption']], kinds=[a['kind'], b['kind']],
                            w=[float(xa['cmdchan_w']), float(xb['cmdchan_w'])],
                            same_state=bool(np.array_equal(xa['state'], xb['state'])),
                            same_image=bool(all(np.array_equal(xa['image'][k], xb['image'][k]) for k in xa['image'])),
                            same_prompt=bool(np.array_equal(xa['tokenized_prompt'], xb['tokenized_prompt'])),
                            action_l1=float(np.abs(xa['actions']-xb['actions']).mean()))
    batch = jax.tree.map(lambda *z: np.stack(z), *[items['base'], items['branch'], items['cf_preserve']])
    from openpi.models import model as base_model
    o = base_model.Observation.from_dict(batch)
    report['B_observation_type'] = type(o).__name__
    report['B_batch_w'] = np.asarray(o.cmdchan_w).tolist()


def part_c(cf=CF):
    from openpi.models import model as base_model
    from openpi.shared import nnx_utils
    native_cfg, config, raw, ds = pipeline(cf, base_init=False)
    params_path = ROOT/'checkpoints/pi05_aloha_full_base/motiona100_20261027_v2_push_s42/5000/params'
    params = base_model.restore_params(str(params_path), restore_type=np.ndarray)
    native_model = native_cfg.model.load(params)
    prefix_cfg, action_cfg = native_model.PaliGemma.llm.module.configs
    m = config.model
    channel = cm.CommandChannel(action_cfg.width, prefix_cfg.width, m.action_dim, m.action_horizon,
                                m.cc_width, m.cc_depth, m.cc_heads, rngs=nnx.Rngs(0))
    cc_model = m.load(dict(params, cmdchan=nnx.state(channel).to_pure_dict()))
    item = ds[len(raw._base)]  # first branch frame (w=1), same transforms as training
    item.pop('actions')
    obs = base_model.Observation.from_dict(jax.tree.map(lambda z: jnp.asarray(z)[None], item))
    noise = jax.random.normal(jax.random.key(7), (1, 2, m.action_horizon, m.action_dim))
    a_n, c_n = nnx_utils.module_jit(native_model.sample_and_check)(cm.native(obs), noise)
    a_c, c_c = nnx_utils.module_jit(cc_model.sample_and_check)(obs, noise)
    report['C_identity_real_fm42'] = bool(np.array_equal(a_n, a_c) and np.array_equal(c_n, c_c))
    report['C_max_abs_diff'] = float(jnp.max(jnp.abs(a_n-a_c)))
    report['C_channel_params'] = sum(int(np.prod(v.shape)) for v in jax.tree.leaves(nnx.state(channel, nnx.Param)))
    report['C_device'] = str(jax.devices()[0])

if __name__ == '__main__':
    out = Path(sys.argv[1])
    for part in sys.argv[2:] or ['a', 'b']:
        t = time.time()
        name, _, cf = part.partition('=')  # b=<CF dir> / c=<CF dir> for H20 mirror names; c needs a GPU
        {'a': part_a, 'b': part_b, 'c': part_c}[name](*([Path(cf)] if cf else []))
        part = name
        report[f'{part}_seconds'] = round(time.time()-t, 1)
        print(json.dumps(report, indent=2, default=str), flush=True)
    out.write_text(json.dumps(report, indent=2, default=str)+'\n')
