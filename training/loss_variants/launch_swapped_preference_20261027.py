"""Thin E4 launcher: v2+push main FM + reference preference + winner SFT.

Uses the NEW E2 data/recipe launcher without changing any source file. The
process-local runtime hook is installed immediately before the training call.
PLAN remains stdlib-only/read-only and does not import JAX.
"""
import argparse
import json
import math
from pathlib import Path
import sys
import launch_push_paired_loss_20261027 as shared


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, add_help=False)
    p.add_argument('--beta', type=float, default=1.)
    p.add_argument('--preference-weight', type=float, default=.1)
    p.add_argument('--winner-sft-weight', type=float, default=.1)
    p.add_argument('--exp-name')
    extra, rest = p.parse_known_args(argv)
    if any(x == '--pair-mode' or x.startswith('--pair-mode=') for x in rest):
        p.error('E4 constructs bidirectional instruction swaps; no --pair-mode option')
    if (not all(math.isfinite(x) for x in (extra.beta, extra.preference_weight, extra.winner_sft_weight))
            or extra.beta <= 0 or extra.preference_weight < 0 or extra.winner_sft_weight < 0):
        p.error('Invalid fixed preference coefficients')
    a = shared.parse_args(['--pair-mode', 'paired']+rest)
    a.exp_name = extra.exp_name or f'explore_e4_swappref_s{a.seed}'
    if Path(a.exp_name).name != a.exp_name or not a.exp_name.startswith('explore_e4_'):
        p.error('Use a fresh explore_e4_* experiment name')
    original_receipt = shared.receipt
    def receipt(args):
        value = original_receipt(args)
        value.update(protocol='anchored_swapped_preference_exploration_20261027_v1',
                     pair_mode='bidirectional_instruction_swap', beta=extra.beta,
                     pair_weight_not_used=True,
                     preference_weight=extra.preference_weight,
                     winner_sft_weight=extra.winner_sft_weight,
                     reference='Frozen copy of initial B0-loaded policy state; same FSDP shards, separate buffers',
                     objective='main push FM + preference_weight*softplus(-beta*((e_policy_loser-e_policy_winner)-(e_reference_loser-e_reference_winner))) + winner_sft_weight*winner_FM',
                     surrogate='14D valid-horizon FM errors; not exact likelihood',
                     paired_objective='Velocity-FM-error surrogate preference plus winner velocity-FM SFT',
                     exposure_note='Adds8positive pairs=16branches/update beyond plain push FM; evaluates4policy+4frozen-reference forwards. Extra pair exposure is shared with the E2 paired control, but auxiliary objectives and forward counts differ.',
                     inference='Unchanged policy params/EMA; reference stored only in train_state',
                     auxiliary_policy_forwards=4, auxiliary_reference_forwards=4,
                     reference_optimizer_updated=False,
                     novelty_claimed=False,
                     limitation='Reference and winner SFT do not prove prevention of all loser-error inflation')
        for name in ('launch_swapped_preference_20261027.py', 'swapped_preference_20261027.py',
                     'swapped_preference_runtime_20261027.py'):
            path = Path(__file__).with_name(name)
            value['source_sha256'][str(path.relative_to(shared.ROOT))] = shared.legacy.sha(path)
        return value
    shared.parse_args = lambda argv=None: a
    shared.receipt = receipt
    original_write = shared.legacy.write_actual_launch
    def write_actual(config, launch):
        trace = original_write(config, launch)
        import paired_runtime
        from swapped_preference_runtime_20261027 import install
        def install_preference(module, **kwargs):
            return install(module, pack=kwargs['pack'], pair_batch_size=kwargs['pair_batch_size'],
                           trace_dir=kwargs['trace_dir'], beta=extra.beta,
                           preference_weight=extra.preference_weight,
                           winner_sft_weight=extra.winner_sft_weight)
        paired_runtime.install = install_preference
        return trace
    shared.legacy.write_actual_launch = write_actual
    try:
        return shared.main([])
    finally:
        shared.legacy.write_actual_launch = original_write
        shared.receipt = original_receipt
        # The script is intended for one launch/process; restoring the public
        # parser also permits CPU contract tests to call PLAN repeatedly.
        shared.parse_args = original_parse


original_parse = shared.parse_args
if __name__ == '__main__':
    main()
