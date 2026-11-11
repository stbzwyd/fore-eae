# Queue retirement — 2026-11-11

Removed the three C query-count/query-LR trials and the D Muon trial from the active training registries on both A100 and physically shared H20. Their existing paused receipts and source remain; new cancellation receipts retain the prior state. The official π0.5 initialization route is also retired: its old waiting state is archived and its direct queue entry now exits without launching work.

The12 C/D evaluations are removed from the active evaluation catalog. Coverage's102 completed evaluations and selectivity's5 completed probes leave their active catalogs as empty lists; frozen original manifests and all results remain. Their dedicated CPU queue entry points cannot be restored by a watchdog. The exit guard is only in each dedicated entry point, not in the shared base supervisor functions used by R1 and historical50.

The obsolete fresh50 generation/evaluation chain is retired, rather than merely waiting under a pause flag. Its CPU supervisor and waiting controller were stopped; original scene plans, partial inputs and logs remain. The currently running historical50 execute50 evaluation is a separate queue and remains active.

IOQ cleanup, performed by the IOQ owner, is reflected in the unified retirement manifest: two unstarted old-development repeats cancelled; future16-job held8 expansion disabled before registration. IOQ added8/core work is preserved.

Eight exact owned A100 CPU processes were stopped. GPU process sets were identical before and after on all three A100 machines; no GPU process received a signal. H20 shared registration changes were deployed through the existing authenticated connection. No checkpoints, scientific results, source files or frozen descriptors were deleted.
