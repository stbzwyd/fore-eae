# Historical50 paired placement, 2026-11-11

The original queue fixed16 task pairs (32 jobs) to A100-3, which is occupied by other users. All32 jobs were checked under their existing job locks: neither model had a STARTED receipt. A new runtime overlay assigns10 whole pairs to A100-1 and6 to A100-2. Each task keeps both models on the same host. The manifest, descriptors, scenes, language, noise, execute50 protocol and model checkpoints are unchanged. Original assignments remain in the frozen files; each migrated launch writes a separate PLACEMENT_OVERRIDE receipt.

The three owned CPU queues were reloaded. Existing GPU workers were preserved. No work waits specifically for A100-3 to become free; new work still obeys the R1/held160/s43/IOQ priorities and true-idle GPU leases.

Historical1000-scene elapsed time totals120.9 GPU-hours per model. Current first tasks run at0.40–0.72 times their historical same-scene elapsed time; allowing slower tasks/startup, two models currently require roughly120–190 GPU-hours. About7 concurrent slots imply17–27 compute-hours; more slots shorten that. Completion is provisionally November12 daytime/evening Beijing, with the prioritized R1 workload included as a scheduling uncertainty. This is an estimate, not a promise based only on the fast adjust_bottle task.
