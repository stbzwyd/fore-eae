# 12-task paired repeat1

Authorization: G4 `claude-bigdiff-rerun-and-swap-probe-20261116`, user asked to execute.

Execute50, 100 original scenes per task, expanded plain and expanded bottleneck.
12 plain jobs + 7 bottleneck jobs are new; 5 completed bottleneck rep1 jobs are reused with their original host labels. Rep1 noise uses SeedSequence([42, scene_seed, episode, call, 1]). B0 is not rerun. All original scores remain the main table; this selected positive/negative subset is an appendix diagnostic, never a best-of replacement.

Finite supervisors run on A100-1/2, global GPU/job leases and process identity checks retained. A100-2 GPU6/7 are dedicated to sibling-probe input preparation and inference after the initial failed jobs released them. A100-1 already started eight jobs; they finish naturally. Later new repeat jobs use GPU0–5. A100-3 remains assigned to LIBERO.

`validation/bigdiff_rep1_20261116/REPORT.md` reports paired progress and 95% scene bootstrap intervals. `CASES.json` lists ALL same-scene/same-noise discordances from rep0 and rep1: both bn-success/plain-failure and the reverse. Videos are illustrative, not aggregate evidence. The five reused jobs ran on A100-3; their host labels remain in the case metadata.

Initial A100-2 launch attempts hit shared-filesystem directory visibility errors. Output directories were precreated; original failed attempt0 logs remain, attempt1 is used. No evaluation protocol changed.
