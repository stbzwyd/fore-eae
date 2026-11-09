"""Isolated s42 command-only query experiment, using the existing small8 FM recipe.

Example: python launch.py --stage s1 --mode inspect
This file registers nothing in the running queues and never changes old source.
"""
import dataclasses
import importlib.util
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
NAME = 'textquery_20261109_bn32_s42'
_spec = importlib.util.spec_from_file_location('textquery_existing_coverage', ROOT/'training/coverage_20261109/launch.py')
coverage = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(coverage)
coverage.JOBS = {NAME: coverage._recipe(NAME, 'small8', seed=42, queries=32)}
_native_configure = coverage.configure
_native_description = coverage.description


def configure(job=NAME, stage='s1', **kwargs):
    cfg = _native_configure(job, stage, **kwargs)
    from textquery_model import TextQueryConfig, TextQueryDataFactory, install_observation_adapter
    install_observation_adapter()
    return dataclasses.replace(cfg, model=TextQueryConfig(**dataclasses.asdict(cfg.model)),
        data=TextQueryDataFactory(cfg.data))


def description(*args, **kwargs):
    report = _native_description(*args, **kwargs)
    report.update(variant='command_only_32_plus_original_state_32',
        instruction_rope='compact content-only token positions; no image/state length input',
        state_rope='unchanged', action_rope='unchanged old full-prefix next_pos',
        parameter_names_and_query_initialization='unchanged craft_skill/craft_state; B0 embedding mean + seeded std .02',
        controls_reused=['P9000', 'bn9000'],new_auxiliary_loss=False)
    return report


coverage.configure = configure
coverage.description = description


def main():
    sys.path.insert(0, str(HERE))
    sys.path.append(str(ROOT/'training/coverage_20261109'))
    if '--job' not in sys.argv and '--job-config' not in sys.argv:
        sys.argv += ['--job', NAME]
    if '--runtime-root' not in sys.argv:
        sys.argv += ['--runtime-root', str(HERE/'runtime')]
    return coverage.main()


if __name__ == '__main__':
    main()
