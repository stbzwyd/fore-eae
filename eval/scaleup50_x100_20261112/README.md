# Historical 50 tasks ×100

Authorization: `user-complete-50x100-select-cases-20261112`. The user explicitly requested all 50×100 and useful examples after the earlier scope rejection. This is an isolated new evaluation queue; no training, checkpoint, seed, task instruction, or execution protocol changes.

Two existing expanded checkpoints: plain and bottleneck s42/9000. Reuse B0's complete **3496/5000**. Execute50, denoise10, horizon50, original native task step limits, seeds, text, normalization and noise match `checkpoint030000_all50_100`.

The old ×20 queue remains paused permanently. New `first20` phase references every complete old result by original path and SHA, and executes only missing scenes into this new directory. Completed old scenes never rerun or count twice. Incomplete artifacts remain in their original directory. New interrupted attempts are archived locally.

The Top5 algorithm is frozen before any new final80 outcome is read. After all 50 tasks have paired complete first20, freeze up to five positive bn−plain tasks ordered by gain, then task name. Episodes20–99 confirm those same tasks. Final80 can run on spare cards before the first20 tail finishes, but its outcomes stay unread by the report until Top5 is frozen. Do not pick a new Top5 from confirmation results. All 50 tasks remain in every full result table; losing tasks and incomplete counts remain visible. Bell/clock and core8 are separately reported pre-existing hypotheses. Videos are selected only from first20; show one matched win and a matched loss for context when available. Selection is illustrative, not an unbiased performance estimate.

`register.py` writes a held manifest and validates old scene reuse on CPU. `check_cpu.py` verifies contract, exact runtime reuse and no duplication. Root integrates `WHITELIST_REQUEST.json` and writes `DISPATCH_RELEASE.json` with `release=true` and the MANIFEST SHA. Only then may `start_node.py` start the finite queue. Old pause/terminal/controller files are never edited.

Core `main_rest` has priority at each GPU claim. Only idle GPU leases are used, no preemption and no H20-3. Initial paired placements reuse existing A100 task locations. No old November13 cutoff is inherited. The finite queue exits after every job reaches a terminal state; missing technical results are never scored as failures.

Outputs: `REPORT.md/json`, `SCREENING_SELECTION.json`, `FIRST20_PROVENANCE.json`, `GOOD_CASES.json`, and complete task tables. Paired scene bootstrap is stratified within each fixed task. B0's historical machine/batch and every reused scene's provenance are kept rather than described as a new same-machine execution.
