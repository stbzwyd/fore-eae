# Old scenes with execution length 25

Authorization: G4 `claude-exec25-oldscene-diag-20261111`, followed by `claude-pause-scaleup50-exec50-20261111`.

B0/30000, expanded plain/9000 and expanded bottleneck/9000 each run the same eight core tasks, historical episode 0–19: 480 episodes total. Three models for a task use the same A100 node. No training or new scenes.

Only rollout execution changes: predict a 50-action block, execute its first 25 actions, then replan. Historical scene seed, instruction, noise function (`42,scene,episode,call`), 10 denoising steps, 50-action prediction horizon, normalization, native task step limits, physical trace and success predicates remain intact. B0 uses its original official source/config; expanded models use their existing source/config. The native task step limits are retained, not globally replaced by core160's limit. A different number of calls naturally consumes more independently keyed noise draws.

`register.py` creates immutable descriptors and 24 jobs; `check_cpu.py` checks registration and source contracts. `controller.py` uses the existing shared idle-GPU locks and job runner. It starts only B0/hammer until a full episode verifies command indices `0,25,50,...`; the first result remains in the final 160. `SMOKE.json` records this evidence. Full dispatch also requires `DISPATCH_RELEASE.json`. Retries follow the global same-contract limit and preserve prior artifacts. Existing evaluation files are not edited.

`report.py` creates REPORT.json/md from completed scene rows, with per-task totals, paired wins/losses, fixed-task stratified scene bootstrap CI, and historical execute50 results alongside. Partial progress is labeled. Reports never resume x100 automatically.

Entry: `/usr/bin/python3 -B eval/exec25_oldscene_20261111/start_node.py` on a100-1/2/3, using existing authenticated connections only.
