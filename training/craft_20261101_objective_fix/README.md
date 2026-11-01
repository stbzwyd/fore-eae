> **Deployment update 2026-11-01 11:56Z:** this revision is now active. New single-GPU smoke is RUNNING (initialization), not yet PASS. See DEPLOYMENT_VERIFIED.json. The earlier preparation description below is retained for provenance.

# CRAFT auxiliary objective repair candidate

This directory is not connected to the active queue. The original implementation,
CPU contracts, single-GPU smoke, and all failed attempts remain intact.

`craft_objective_model_20261101.py` supplies `CraftObjectiveFixConfig` and
`CraftObjectiveFixPi0`, subclasses of the memory-repaired implementation. Only
`_auxiliary` changes; the original 32D demonstrated FM objective is inherited.

- `L_skill`: score on executed coordinates 0:14 and `craft_anchor_tmask`.
- Its normalization `1 + mean(actions**2)` uses precisely the same coordinates
  and timesteps as its error.
- `L_change`: positive regression on 0:14 and `craft_ref_tmask`.
- `L_preserve`: positive regression on 0:14 and `craft_anchor_tmask`.
- Temperature, auxiliary coefficients, reference sampling, masks and gradient
  routing otherwise retain their current definitions.

All native, serial and staged paths invoke `model.compute_loss_and_metrics`,
which dispatches to this one `_auxiliary` implementation. An adopting launcher
must use `CraftObjectiveFixConfig.create`; no three-way copy of the objective is
needed. The existing launchers do not import this candidate.

This is a change in objective, not a memory-equivalent optimization. When padding
error is zero and the time support is unchanged, switching MSE from 32D to 14D
raises the physical-coordinate regression contribution by 32/14. General scores
also change through their matching normalization and temporal support. Therefore
old equivalence proofs cannot certify this recipe. Keep the old coefficients as
an explicit first exploration choice and record physical auxiliary gradient
scales; do not silently call the losses identical.

CPU helper checks and receipts live in `docs/research_20261101/`:

- `validate_craft_scoring_repair.py`: padding/boundary counterexamples, zero
  gradients outside support, nonzero gradients on support, normalization, JIT,
  zero-mask handling.
- `validate_craft_scoring_direction.py`: isolated regression/contrast directions
  in output space. It does not repeat the invalid combined-loss P5 inference.

Before production adoption, use a new recipe/receipt and rerun the existing
applicable architecture, data and gradient-routing contracts, plus verify all
three training paths implement the same **new** total objective. Then follow the
already-authorized GPU smoke procedure. No new scientific screening gate is
introduced by these technical checks.
