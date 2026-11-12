# Core main_rest independent confirmation

Complete: False; five-model shared scenes 0/480; registered 2400 model-scenes.

| Model | Complete /480 | Successes on own completed |
|---|---:|---:|
| B0 | 5 | 5 |
| expanded_plain | 1 | 1 |
| expanded_bn | 2 | 2 |
| P9000 | 0 | 0 |
| bn9000 | 0 | 0 |

Partial totals have different denominators; use paired comparisons below.

| Task | B0 | Expanded plain | Expanded bn | P9000 | bn9000 |
|---|---:|---:|---:|---:|---:|
| beat_block_hammer | 5/5 | 1/1 | 1/1 | 0/0 | 0/0 |
| blocks_ranking_size | 0/0 | 0/0 | 0/0 | 0/0 | 0/0 |
| click_alarmclock | 0/0 | 0/0 | 0/0 | 0/0 | 0/0 |
| click_bell | 0/0 | 0/0 | 1/1 | 0/0 | 0/0 |
| handover_block | 0/0 | 0/0 | 0/0 | 0/0 | 0/0 |
| move_can_pot | 0/0 | 0/0 | 0/0 | 0/0 | 0/0 |
| move_pillbottle_pad | 0/0 | 0/0 | 0/0 | 0/0 | 0/0 |
| move_stapler_pad | 0/0 | 0/0 | 0/0 | 0/0 | 0/0 |

Main-rest paired comparisons:
```json
{
  "expanded_bn_minus_expanded_plain": {
    "n": 1,
    "a_successes": 1,
    "b_successes": 1,
    "wins": 0,
    "losses": 0,
    "ties": 1,
    "delta_pp": 0.0,
    "ci95_pp": [
      0.0,
      0.0
    ],
    "bootstrap": "5000 paired resamples within fixed task"
  },
  "bn9000_minus_P9000": {
    "n": 0
  },
  "expanded_bn_minus_B0": {
    "n": 1,
    "a_successes": 1,
    "b_successes": 1,
    "wins": 0,
    "losses": 0,
    "ties": 1,
    "delta_pp": 0.0,
    "ci95_pp": [
      0.0,
      0.0
    ],
    "bootstrap": "5000 paired resamples within fixed task"
  }
}
```

Bell/clock paired comparisons:
```json
{
  "expanded_bn_minus_expanded_plain": {
    "n": 0
  },
  "bn9000_minus_P9000": {
    "n": 0
  }
}
```

Two-pair aggregate (480 shared scenes when complete):
```json
{
  "unique_scenes": 0,
  "paired_observations": 0
}
```

Including original core160 (640 shared scenes when complete):
```json
{
  "unique_scenes": 160,
  "paired_observations": 320,
  "delta_pp": 10.9375,
  "ci95_pp": [
    5.625,
    16.25
  ],
  "bootstrap": "5000 within-task scene resamples; both model-pair differences carried together for each sampled scene. This is not 960/1280 independent scenes."
}
```

Frozen core8 main_rest ep40–99, execute25. All main_rest results retained. Original core160 is separately identified; original + new is an expanded estimate, not independent replication.
