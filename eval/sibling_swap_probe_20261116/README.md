# Sibling task instruction swap, frozen policies

Authorization: G4 `claude-bigdiff-rerun-and-swap-probe-20261116`, user requested execution.

Five task pairs, both directions, eight unique source tasks. Historical scenes ep0–29 are frozen in PANEL.json. A successful expert trajectory is planned once and replayed on the same scene; observations are sampled at start, floor(0.25*N), floor(0.5*N). Only these three images/state records are saved, shared by all five models. Expert failures remain missing; no alternative scenes or policy rollout substitutions.

Models: expanded plain, expanded bottleneck, P9000, bn9000, B0. Each observation yields three chunks: original command/noise0, sibling command/noise0, original command/noise1. L2 uses only first25 actions, first14 physical dimensions after native output transforms. Report numerator, denominator, their ratio, per direction medians, scene-cluster bootstrap CI, and paired ratio differences for bn-vs-plain. A tiny denominator is explicitly flagged and excluded from ratio summaries. This measures conditional action sensitivity, not successful or semantically correct action switching.

Each directed pair uses the other task's frozen episode-index-matched task instruction. Physical feasibility of that instruction in the source scene is not assumed. click_bell vs click_alarmclock is the visually distinct task-family control, still evaluated on identical observations within each comparison.

First-grasp hand/target classification is omitted: an open-loop joint chunk does not establish actual contact or target identity. No classifier-based claims are invented.

The finite shared queue uses A100-2 GPU6/7, finishes expert inputs, then runs five models; A100-1 remains available for repeat evaluations. Output: validation/sibling_swap_probe_20261116/{REPORT.md,REPORT.json,inputs,results}. No training changes are authorized until B is reported and the repair spec exists. LIBERO training is independent.
