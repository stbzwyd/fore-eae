"""Capture full-precision native metrics without changing model/training code."""
import json
import math
import os
from pathlib import Path
import runpy
import sys
import time

# The sibling orchestration script is named queue.py. Do not let it shadow
# Python's standard queue module when training dependencies import it.
sys.path = [p for p in sys.path if Path(p or '.').resolve() != Path(__file__).resolve().parent]
import wandb

original_log = wandb.log
original_init = wandb.init


def log(data, *args, **kwargs):
    values = {}
    for key, value in data.items():
        if getattr(value, 'ndim', 0) != 0:
            continue
        try:
            values[key] = float(value)
        except (TypeError, ValueError):
            continue
    if not values:
        return original_log(data, *args, **kwargs)
    row = dict(step=kwargs.get('step'), epoch=time.time(), metrics=values)
    with Path(os.environ['CMDCHAN_METRICS']).open('a') as f:
        f.write(json.dumps(row)+'\n')
    if not all(math.isfinite(v) for v in values.values()):
        raise FloatingPointError('Nonfinite native train metrics; see metrics.jsonl')
    return original_log(data, *args, **kwargs)


def init(*args, **kwargs):
    global original_log
    result = original_init(*args, **kwargs)
    # wandb.init replaces module-level log; capture the actual run's callable.
    original_log = wandb.log
    wandb.log = log
    return result


wandb.init = init
target, *arguments = sys.argv[1:]
sys.argv = [target, *arguments]
runpy.run_path(target, run_name='__main__')
