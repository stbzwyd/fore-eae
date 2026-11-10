# H20-2 / A100 priority and IOQ final report handoff

- Reviewed G4 claude-h202-fill-20261110 and selectivity text. At 14:17 Beijing, small8 plain s43 had 17 PENDING and bn s43 had 17 WAIT_VERIFIED_CHECKPOINT; neither model had any STARTED receipt or output. All 34 were technically movable before dispatch.
- H20-2 validation subsequently failed: core scene JSON matched, but held8 scene/expert caches and two launch entrypoints were missing. Root selected FALLBACK_A100. No migration overlay was written; all 34 jobs stay in the original A100 queue.
- New-allocation priority is curve4 bn core160 > curveall plain core160 > IOQ added8 > curveall bn. Already-running workers continue. The two IOQ slots per A100 host are respected: when both are occupied, lower-priority work may use other empty cards.
- Source interfaces reusable for a future H20 deployment: eval/coverage_20261109/launch_job.py -> validation/scaleup_20261104/launch_eval.py (held8) or eval/hard_pool_20261105/launch.py (core), both supporting H20 Vulkan/shared output. The coverage controller itself remains A100-only.
- Frozen core input: eval/scene_manifest_20261029_100pt/panels, screen2 episodes20–39, noise0; held8 input: validation/unseen_e0_20261106/scenes/<task>/{panels,expert}, episodes0–19, noise0/1, SHA bindings in the existing 34 descriptors.
- IOQ final condition: wait for both complete paired added8 repeats plus complete core160. Pool official expert-feasible/nontrivial paired rows; arm delta>0 OR grasp->push delta>0 versus bn9000, AND core successes>=120/160. No extra p-value or minimum-effect threshold. Missing trajectories or unequal raw row coverage cannot pass.
- Positive decision atomically publishes 16 jobs (eight held8 tasks × two noise repeats) to validation/ioq_20261109/final_20261110/FINAL_MANIFEST.json. The checkpoint and exact DECISION SHA bind every final job. Negative decision is NO_ADVANCE; no held8 jobs. The original51-job MANIFEST and eight locked r0 descriptors remain unchanged. This is one final configuration/report, with two noise repeats.
- CPU checks: three functional checks PASS. A one-shot gate check returns WAIT_COMPLETE_DEVELOPMENT, without registering held8. No GPU process, controller reload, SSH or Git operation was performed.

Deployment by root:
1. Reload only the CPU --run/--supervise processes for coverage/ioq on three A100 machines. Never signal train_runner or GPU children.
2. Start one CPU watcher in robotwin-sim environment: python -B -u eval/ioq_20261109/final_gate_20261110.py --run.
3. Dashboard may read final_20261110/DECISION.json (missing=waiting, ADVANCE_FINAL_HELD8=eligible, NO_ADVANCE=no held8), then merge FINAL_MANIFEST jobs if present.
