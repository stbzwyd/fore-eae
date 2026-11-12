# Execute25 old-scene diagnostic

Complete: True; shared scenes 160/160; completed per model B0=160, expanded_plain=160, expanded_bn=160

| task | common n | B0 execute25 | plain execute25 | bn execute25 | B0 / plain / bn execute50 |
|---|---:|---:|---:|---:|---|
| beat_block_hammer | 20 | 18 | 20 | 19 | 16 / 18 / 20 / 20 |
| blocks_ranking_size | 20 | 9 | 6 | 6 | 9 / 7 / 7 / 20 |
| click_alarmclock | 20 | 7 | 14 | 18 | 12 / 13 / 14 / 20 |
| click_bell | 20 | 13 | 12 | 15 | 13 / 10 / 13 / 20 |
| handover_block | 20 | 11 | 15 | 14 | 8 / 13 / 13 / 20 |
| move_can_pot | 20 | 15 | 16 | 15 | 13 / 16 / 10 / 20 |
| move_pillbottle_pad | 20 | 18 | 19 | 15 | 11 / 12 / 11 / 20 |
| move_stapler_pad | 20 | 9 | 11 | 8 | 7 / 4 / 4 / 20 |

Paired execute25 bn−plain: {"n": 160, "a_successes": 110, "b_successes": 113, "wins": 21, "losses": 24, "ties": 115, "delta_pp": -1.875, "ci95_pp": [-10.0, 6.25], "bootstrap": "5000 resamples within each fixed task, paired scene rows; no independent training-seed claim"}

Paired execute25 bn−B0: {"n": 160, "a_successes": 110, "b_successes": 100, "wins": 32, "losses": 22, "ties": 106, "delta_pp": 6.25, "ci95_pp": [-1.875, 15.0], "bootstrap": "5000 resamples within each fixed task, paired scene rows; no independent training-seed claim"}

Same old scenes, checkpoint and native episode limits; only execute50 to25. No training; x100 remains paused until review.
