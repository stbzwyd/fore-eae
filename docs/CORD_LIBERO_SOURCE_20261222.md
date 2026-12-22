# CORD and LIBERO training source update

This branch extends the relation-CF pilot with the current research scripts for instruction following, counterfactual training, the dual-query bottleneck and LIBERO evaluation. The publication layout follows the pilot. For the original run layout, place the LIBERO experiment folder beside the EAE run as `20261116_pi05_libero_bottleneck`.

Lab-specific dispatch, transfer and environment setup are maintained separately. Supply your own task assets, model checkpoints, datasets, runtime environment and compute allocation. Set `LIBERO_EVAL_HOST` and the comma-separated `CORD_EVAL_HOSTS` for host-specific evaluation. This is a source snapshot. No training or evaluation was run as part of this update.
