"""Launcher for step_eval_canon.py: eae_launch.py orchestration (servers, sims, retries, resume) unchanged.
eae_launch's --worker only accepts step_eval.py / step_oracle.py and its summary only recognises those names;
this wrapper lifts both without editing eae_launch.py (step_eval_canon.py writes step_eval.py's result format).

  JAX python: python step_canon_launch.py --name e5v2_score_n8 --checkpoint <s3v2> --variant check --arm step \
      --worker step_eval_canon.py --conditions step,arm,object,motion --candidates 8 --select score \
      --expert-source results/e0_b0_dev8 --tasks @dev_8.txt --episodes 0-19 --gpus 0-3 --sims-per-gpu 2 --port-base 61000
"""
import argparse

import eae_launch

add_argument = argparse.ArgumentParser.add_argument


def patched(self, *names, **kwargs):
    if '--worker' in names:
        kwargs['choices'] = (*kwargs['choices'], 'step_eval_canon.py')
    return add_argument(self, *names, **kwargs)


summarize = eae_launch.summarize


def summarize_canon(spec):
    return summarize(dict(spec, worker='step_eval.py') if spec.get('worker') == 'step_eval_canon.py' else spec)


argparse.ArgumentParser.add_argument = patched
eae_launch.summarize = summarize_canon
eae_launch.main()
