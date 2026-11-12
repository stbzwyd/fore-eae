# Core main_rest independent confirmation

Complete: False; five-model shared scenes 45/480; registered 2400 model-scenes.

| Model | Complete /480 | Successes on own completed |
|---|---:|---:|
| B0 | 99 | 74 |
| expanded_plain | 100 | 77 |
| expanded_bn | 98 | 87 |
| P9000 | 46 | 32 |
| bn9000 | 59 | 53 |

Partial totals have different denominators; use paired comparisons below.

| Task | B0 | Expanded plain | Expanded bn | P9000 | bn9000 |
|---|---:|---:|---:|---:|---:|
| beat_block_hammer | 21/24 | 21/23 | 24/25 | 20/22 | 20/22 |
| blocks_ranking_size | 4/6 | 1/3 | 1/4 | 1/4 | 1/4 |
| click_alarmclock | 14/21 | 23/28 | 29/31 | 11/20 | 32/33 |
| click_bell | 16/22 | 9/18 | 25/28 | 0/0 | 0/0 |
| handover_block | 9/11 | 8/10 | 8/10 | 0/0 | 0/0 |
| move_can_pot | 10/15 | 15/18 | 0/0 | 0/0 | 0/0 |
| move_pillbottle_pad | 0/0 | 0/0 | 0/0 | 0/0 | 0/0 |
| move_stapler_pad | 0/0 | 0/0 | 0/0 | 0/0 | 0/0 |

Main-rest paired comparisons:
```json
{
  "expanded_bn_minus_expanded_plain": {
    "n": 82,
    "a_successes": 74,
    "b_successes": 62,
    "wins": 16,
    "losses": 4,
    "ties": 62,
    "delta_pp": 14.634146341463415,
    "ci95_pp": [
      4.878048780487805,
      24.390243902439025
    ],
    "bootstrap": "5000 paired resamples within fixed task"
  },
  "bn9000_minus_P9000": {
    "n": 46,
    "a_successes": 40,
    "b_successes": 32,
    "wins": 10,
    "losses": 2,
    "ties": 34,
    "delta_pp": 17.391304347826086,
    "ci95_pp": [
      6.521739130434782,
      30.434782608695652
    ],
    "bootstrap": "5000 paired resamples within fixed task"
  },
  "expanded_bn_minus_B0": {
    "n": 81,
    "a_successes": 73,
    "b_successes": 62,
    "wins": 16,
    "losses": 5,
    "ties": 60,
    "delta_pp": 13.580246913580247,
    "ci95_pp": [
      3.7037037037037037,
      23.45679012345679
    ],
    "bootstrap": "5000 paired resamples within fixed task"
  }
}
```

Bell/clock paired comparisons:
```json
{
  "expanded_bn_minus_expanded_plain": {
    "n": 46,
    "a_successes": 43,
    "b_successes": 32,
    "wins": 13,
    "losses": 2,
    "ties": 31,
    "delta_pp": 23.91304347826087,
    "ci95_pp": [
      8.695652173913043,
      39.130434782608695
    ],
    "bootstrap": "5000 paired resamples within fixed task"
  },
  "bn9000_minus_P9000": {
    "n": 20,
    "a_successes": 19,
    "b_successes": 11,
    "wins": 8,
    "losses": 0,
    "ties": 12,
    "delta_pp": 40.0,
    "ci95_pp": [
      20.0,
      60.0
    ],
    "bootstrap": "5000 paired resamples within fixed task"
  }
}
```

Two-pair aggregate (480 shared scenes when complete):
```json
{
  "unique_scenes": 45,
  "paired_observations": 90,
  "delta_pp": 14.444444444444445,
  "ci95_pp": [
    5.555555555555555,
    23.333333333333332
  ],
  "bootstrap": "5000 within-task scene resamples; both model-pair differences carried together for each sampled scene. This is not 960/1280 independent scenes."
}
```

Including original core160 (640 shared scenes when complete):
```json
{
  "unique_scenes": 205,
  "paired_observations": 410,
  "delta_pp": 11.707317073170731,
  "ci95_pp": [
    7.073170731707317,
    16.341463414634145
  ],
  "bootstrap": "5000 within-task scene resamples; both model-pair differences carried together for each sampled scene. This is not 960/1280 independent scenes."
}
```

Frozen core8 main_rest ep40–99, execute25. All main_rest results retained. Original core160 is separately identified; original + new is an expanded estimate, not independent replication.
