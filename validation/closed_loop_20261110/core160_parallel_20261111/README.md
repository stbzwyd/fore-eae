# Existing core160 execution partition

This is the existing nocf bottleneck core160 evaluation split by task, not a new evaluation panel. The checkpoint, expert-accepted scene panel, episodes 20–39, noise replicate 0, execute25, and standard original instruction are unchanged. The original worker on A100-2 GPU6 retains `click_alarmclock`; its two preceding tasks (40 scenes) are already complete. Five untouched tasks are independently dispatched on A100-1, one GPU per task.

The original `eae_run.noise(scene_seed, episode, call, replicate)` does not use task-list position or shard index. Native worker and model files are unchanged.

A persistent thread in the supervised A100-2 closure controller waits for the current task's 20 complete result files, validates the original owned process tree by UID/startticks/argv, and sends SIGTERM only to that original job tree at the boundary. The original task results are preserved. The parent is marked `DELEGATED` (not scientific failure) while the remaining task jobs finish. Any already-created next-scene setup logs are retained. The parent cannot automatically rerun while delegated. A handoff error is explicitly surfaced as `HANDOFF_ERROR`.

Shard outputs have separate directories. The aggregator copies only real result files into missing canonical task/episode positions, records each source path and SHA256, rejects conflicting complete rows, and calls the unchanged native summary function. The resulting canonical summary is one unique 160-scene result. Full original and shard directories remain available.

At 2026-11-11 06:37Z, the first shard `click_bell` is assigned A100-1 GPU4, its policy service is ready, and four tasks await free GPUs. Historical50 CPU dispatch has resumed with the global priority guard; pending core shards precede historical50. Other running GPUs were not interrupted.
