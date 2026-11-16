"""Official LIBERO recipe with only the existing 32+32 interface changed.

Official pi05_libero disables proprioceptive text and has no suffix state token.
The command-free query branch therefore sees images, with all text masked.
No RoboTwin data adapters, auxiliary losses, or staged optimizer resets.
"""
import argparse
import dataclasses
import json
import os
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
E = HERE.parent/'20261020_eae'
POLICY = E/'code/pi05'
os.environ['HF_LEROBOT_HOME'] = str(HERE/'data')
os.environ['HF_DATASETS_CACHE'] = str(HERE/'hf_datasets_cache')
for path in [E/'training/dependencies', POLICY/'scripts',
             POLICY/'packages/openpi-client/src', POLICY/'src',
             E/'training/loss_variants']:
    sys.path.insert(0, str(path))

import flax.nnx as nnx
import jax.numpy as jnp
from openpi.models import pi0_config
from openpi.training import config, optimizer
from craft_model_20261031 import CraftPi0Config, CraftPi0, CraftWeightLoader


@dataclasses.dataclass(frozen=True)
class LiberoBottleneckConfig(CraftPi0Config):
    def inputs_spec(self, *, batch_size=1):
        return pi0_config.Pi0Config.inputs_spec(self, batch_size=batch_size)

    def create(self, rng):
        return LiberoBottleneck(self, rngs=nnx.Rngs(rng))


class LiberoBottleneck(CraftPi0):
    def _query_kv(self, obs, queries, *, text=True, return_hidden=False):
        if not text:
            obs = dataclasses.replace(obs,
                tokenized_prompt=jnp.zeros_like(obs.tokenized_prompt),
                tokenized_prompt_mask=jnp.zeros_like(obs.tokenized_prompt_mask))
        return super()._query_kv(obs, queries, text=True, return_hidden=return_hidden)


def configure(smoke=False):
    plan = json.loads((HERE/'PLAN.json').read_text())
    model = LiberoBottleneckConfig(pi05=True, action_horizon=10,
                                  discrete_state_input=False, craft_fm_only=True)
    data = config.LeRobotLiberoDataConfig(
        repo_id=plan['train_dataset'], base_config=config.DataConfig(prompt_from_task=True),
        extra_delta_transform=False,
        assets=config.AssetsConfig(assets_dir=str(Path(plan['official_baseline'])/'assets'),
                                   asset_id=plan['train_dataset']))
    return config.TrainConfig(name='pi05_libero_bottleneck',
        exp_name='bn32x32_base_s42_smoke50_attempt2' if smoke else 'bn32x32_base_s42_30k',
        model=model, data=data, batch_size=256, num_train_steps=50 if smoke else 30000,
        lr_schedule=optimizer.CosineDecaySchedule(**plan['lr']),
        optimizer=optimizer.AdamW(clip_gradient_norm=1.0), ema_decay=.999, seed=42,
        weight_loader=CraftWeightLoader(plan['initialization'], True, 42,
                                       str(HERE/'query_init_mean.npy')),
        fsdp_devices=8, checkpoint_base_dir=str(HERE/'checkpoints'),
        assets_base_dir=str(HERE/'assets'), save_interval=1000, keep_period=5000,
        log_interval=10, wandb_enabled=False)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--mode', choices=['inspect', 'train'], default='inspect')
    p.add_argument('--smoke', action='store_true')
    args = p.parse_args()
    cfg = configure(args.smoke)
    if args.mode == 'inspect':
        report = dataclasses.asdict(cfg)
        report['status'] = 'CONFIG_PASS'
        obs, actions = cfg.model.inputs_spec(batch_size=256)
        assert actions.shape == (256, 10, 32)
        assert cfg.model.craft_fm_only and cfg.model.discrete_state_input is False
        assert cfg.model.ck_queries == 0 and not cfg.model.fs_offsets
        assert Path(cfg.weight_loader.params_path).is_dir()
        assert (Path(cfg.data.assets.assets_dir)/cfg.data.repo_id/'norm_stats.json').is_file()
        (HERE/'CONFIG_CHECK.json').write_text(json.dumps(report, default=str, indent=2))
        print(json.dumps(report, default=str, indent=2))
        return
    if not (HERE/'DATA_READY.json').exists():
        raise RuntimeError('Official LeRobot dataset preparation is not complete')
    import train
    # This frozen trainer passes num_workers explicitly; the newer loader reads
    # it from config. Adapt this process only, preserving the same worker count.
    from openpi.training import data_loader
    native_loader = data_loader.create_data_loader
    def compatible_loader(config, *, num_workers=None, **kwargs):
        if num_workers is not None:
            config = dataclasses.replace(config, num_workers=num_workers)
        return native_loader(config, **kwargs)
    data_loader.create_data_loader = compatible_loader
    import logging
    import re
    import math
    import datetime
    class Progress(logging.Handler):
        def emit(self, record):
            message = record.getMessage()
            match = re.search(r'Step (\d+): (.*)', message)
            if match:
                values = dict((k, float(v)) for k, v in re.findall(
                    r'(\w+)=([-+\d.eE]+|nan|inf)', match[2]))
                if not all(math.isfinite(v) for v in values.values()):
                    raise FloatingPointError('Nonfinite training metric: '+message)
                report = dict(step=int(match[1])+1, metrics=values, smoke=args.smoke,
                              utc=datetime.datetime.now(datetime.timezone.utc).isoformat())
                tmp = HERE/'STEP.pending.json'
                tmp.write_text(json.dumps(report)); os.replace(tmp, HERE/'STEP.json')
    logging.getLogger().addHandler(Progress())
    train.main(cfg)


if __name__ == '__main__':
    main()
