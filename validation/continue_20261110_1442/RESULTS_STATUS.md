# Continued-run status snapshot
2026-11-10T14:44:46.446588+00:00

No queue changes or restarts were performed. Counts marked STARTED_NO_EXIT mean a durable start receipt with no exit, not an independent GPU liveness check.

## coverage_20261109
{'COMPLETE': 73, 'STARTED_NO_EXIT': 6, 'PENDING': 23, 'PAUSED_BY_USER_RESEARCH_FOCUS_20261109': 12}
- curve4_20261109_plain_s42__core160_r0: COMPLETE; 114/160 observed episodes (progress only; unpaired partial fractions are not compared).
- curve4_20261109_bn_s42__core160_r0: COMPLETE; 119/160 observed episodes (progress only; unpaired partial fractions are not compared).
- curveall_20261109_plain_s42__core160_r0: COMPLETE; 95/160 observed episodes (progress only; unpaired partial fractions are not compared).
- curveall_20261109_bn_s42__core160_r0: STARTED_NO_EXIT; 65/88 observed episodes (progress only; unpaired partial fractions are not compared).
- small8_20261109_plain_s43__core160_r0: STARTED_NO_EXIT; 99/137 observed episodes (progress only; unpaired partial fractions are not compared).
- small8_20261109_bn_s43__core160_r0: STARTED_NO_EXIT; 97/127 observed episodes (progress only; unpaired partial fractions are not compared).
## ioq_20261109
{'COMPLETE': 26, 'STARTED_NO_EXIT': 4, 'PENDING': 21}
## closed_loop_20261110
{'STARTED_NO_EXIT': 5, 'COMPLETE': 1, 'PENDING': 30}
- closed1110_B0__core160_r0: STARTED_NO_EXIT; 30/38 observed episodes (progress only; unpaired partial fractions are not compared).
- closed1110_B0__held160_r0: STARTED_NO_EXIT; 57/63 observed episodes (progress only; unpaired partial fractions are not compared).
- closed1110_P9000__held160_r0: COMPLETE; 147/160 observed episodes (progress only; unpaired partial fractions are not compared).
- closed1110_bn9000__held160_r0: STARTED_NO_EXIT; 132/149 observed episodes (progress only; unpaired partial fractions are not compared).
- closed1110_expanded_plain__held160_r0: STARTED_NO_EXIT; 135/147 observed episodes (progress only; unpaired partial fractions are not compared).
- closed1110_expanded_bn__held160_r0: STARTED_NO_EXIT; 81/99 observed episodes (progress only; unpaired partial fractions are not compared).
## scaleup50_reuse_20261110
{'PENDING': 100}

New complete outputs since 10:45Z: curveall35 plain core160 95/160; curveall35 bottleneck held8 now all16 task×noise jobs complete; P9000 held160 147/160. The latter two only indicate availability here; no new full E0 inference/recalculation was run.
IOQ now has four common complete added8 tasks ×two noises, not the full eight-task panel. small8 s43 core and held160 comparison remain incomplete.
Dashboard was fresh within5min at initial inspection; R1 plain absent from running table is delegated to the training/transfer agent, not labeled a failure.
