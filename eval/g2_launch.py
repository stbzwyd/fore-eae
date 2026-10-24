"""G2 launcher: eae_launch.py orchestration (servers, sims, retries, resume) with the g2_retry.py worker.
eae_launch's --worker only accepts the step workers; this wrapper lifts that choice list without editing eae_launch.py.
Writes results/<name>/g2_config.json first (refuses a changed config on resume).

  JAX python: python g2_launch.py --config '{"source": ["e1_b0_exec25_dev1", "e1_b0_exec25_dev2"], ...}' \
      --name g2_b0_exec25_dev8 --checkpoint <B0> --variant base --arm step --worker g2_retry.py --execute 25 \
      --tasks @dev_8.txt --episodes 0-19 --gpus 0-7 --sims-per-gpu 2 --max-retries 30
"""
import argparse
import json
from pathlib import Path
import sys

import eae_launch

HERE = Path(__file__).resolve().parent

config_arg = sys.argv.index('--config')
config = json.loads(sys.argv[config_arg+1]); del sys.argv[config_arg:config_arg+2]
name = sys.argv[sys.argv.index('--name')+1]
path = HERE/'results'/name/'g2_config.json'
if path.exists():
    assert json.loads(path.read_text()) == config, f'g2 config changed for {path}'
eae_launch.atomic(path, config)

add_argument = argparse.ArgumentParser.add_argument


def patched(self, *names, **kwargs):
    if '--worker' in names:
        kwargs['choices'] = (*kwargs['choices'], 'g2_retry.py')
    return add_argument(self, *names, **kwargs)


argparse.ArgumentParser.add_argument = patched
eae_launch.main()
