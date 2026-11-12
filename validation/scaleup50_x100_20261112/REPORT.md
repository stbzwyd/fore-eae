# 50 tasks ×100, historical execute50

Complete: False. Old ×20 results are reused by path/SHA; no reruns or double counting.

| Model | Completed /5000 | Successes on own completed |
|---|---:|---:|
| B0 | 5000 | 3496 |
| expanded_plain | 949 | 655 |
| expanded_bn | 942 | 635 |

Partial denominators differ. All differences below use paired completed scenes only.

First20 selection: WAIT_ALL_50_FIRST20

| Task | B0 | Expanded plain | Expanded bn | Paired bn−plain (pp) |
|---|---:|---:|---:|---:|
| adjust_bottle | 99/100 | 20/20 | 19/20 | -5.00 |
| beat_block_hammer | 79/100 | 18/20 | 20/20 | +10.00 |
| blocks_ranking_rgb | 77/100 | 13/20 | 10/20 | -15.00 |
| blocks_ranking_size | 43/100 | 7/20 | 7/20 | +0.00 |
| click_alarmclock | 68/100 | 13/20 | 14/20 | +5.00 |
| click_bell | 48/100 | 10/20 | 13/20 | +15.00 |
| dump_bin_bigbin | 96/100 | 20/20 | 18/20 | -10.00 |
| grab_roller | 98/100 | 19/20 | 20/20 | +5.00 |
| handover_block | 53/100 | 13/20 | 13/20 | +0.00 |
| handover_mic | 98/100 | 20/20 | 18/20 | -10.00 |
| hanging_mug | 13/100 | 3/20 | 0/20 | -15.00 |
| lift_pot | 97/100 | 18/20 | 17/20 | -5.00 |
| move_can_pot | 46/100 | 16/20 | 10/20 | -30.00 |
| move_pillbottle_pad | 46/100 | 12/20 | 11/20 | -5.00 |
| move_playingcard_away | 85/100 | 17/20 | 18/20 | +5.00 |
| move_stapler_pad | 22/100 | 4/20 | 4/20 | +0.00 |
| open_laptop | 92/100 | 17/20 | 17/20 | +0.00 |
| open_microwave | 74/100 | 9/20 | 15/20 | +30.00 |
| pick_diverse_bottles | 59/100 | 11/20 | 7/20 | -20.00 |
| pick_dual_bottles | 68/100 | 15/20 | 14/20 | -5.00 |
| place_a2b_left | 80/100 | 15/20 | 16/20 | +5.00 |
| place_a2b_right | 68/100 | 13/20 | 13/20 | +0.00 |
| place_bread_basket | 61/100 | 13/20 | 12/20 | -5.00 |
| place_bread_skillet | 65/100 | 12/20 | 16/20 | +20.00 |
| place_burger_fries | 95/100 | 18/20 | 19/20 | +5.00 |
| place_can_basket | 45/100 | 14/20 | 11/20 | -15.00 |
| place_cans_plasticbox | 48/100 | 7/20 | 14/20 | +35.00 |
| place_container_plate | 95/100 | 18/20 | 17/20 | -5.00 |
| place_dual_shoes | 68/100 | 8/20 | 13/20 | +25.00 |
| place_empty_cup | 96/100 | 18/20 | 20/20 | +10.00 |
| place_fan | 74/100 | 13/20 | 11/20 | -10.00 |
| place_mouse_pad | 31/100 | 6/20 | 10/20 | +20.00 |
| place_object_basket | 74/100 | 15/20 | 16/20 | +5.00 |
| place_object_scale | 74/100 | 15/20 | 10/20 | -25.00 |
| place_object_stand | 90/100 | 17/20 | 16/20 | -5.00 |
| place_phone_stand | 62/100 | 17/20 | 14/20 | -15.00 |
| place_shoe | 79/100 | 19/20 | 13/20 | -30.00 |
| press_stapler | 85/100 | 17/20 | 18/20 | +5.00 |
| put_bottles_dustbin | 77/100 | 13/20 | 10/20 | -15.00 |
| put_object_cabinet | 38/100 | 8/20 | 7/20 | -5.00 |
| rotate_qrcode | 85/100 | 15/20 | 15/19 | +5.26 |
| scan_object | 44/100 | 8/20 | 9/20 | +5.00 |
| shake_bottle | 100/100 | 20/20 | 20/20 | +0.00 |
| shake_bottle_horizontally | 99/100 | 20/20 | 20/20 | +0.00 |
| stack_blocks_three | 60/100 | 9/20 | 4/20 | -25.00 |
| stack_blocks_two | 90/100 | 16/20 | 16/20 | +0.00 |
| stack_bowls_three | 77/100 | 4/5 | 1/1 | +100.00 |
| stack_bowls_two | 92/100 | 2/2 | 2/2 | +0.00 |
| stamp_seal | 49/100 | 9/20 | 7/20 | -10.00 |
| turn_switch | 34/100 | 1/2 | 0/0 | — |

first20 comparisons:
```json
{
  "core8": {
    "expected": 160,
    "bn_minus_plain": {
      "n": 160,
      "a_successes": 92,
      "b_successes": 93,
      "wins": 24,
      "losses": 25,
      "ties": 111,
      "delta_pp": -0.625,
      "ci95_pp": [
        -9.375,
        8.125
      ],
      "bootstrap": "5000 paired empirical scene resamples, stratified within fixed task; both models share each sampled scene"
    },
    "bn_minus_B0": {
      "n": 160,
      "a_successes": 92,
      "b_successes": 89,
      "wins": 27,
      "losses": 24,
      "ties": 109,
      "delta_pp": 1.875,
      "ci95_pp": [
        -6.875,
        10.625
      ],
      "bootstrap": "5000 paired empirical scene resamples, stratified within fixed task; both models share each sampled scene"
    },
    "plain_minus_B0": {
      "n": 160,
      "a_successes": 93,
      "b_successes": 89,
      "wins": 27,
      "losses": 23,
      "ties": 110,
      "delta_pp": 2.5,
      "ci95_pp": [
        -6.25,
        11.25
      ],
      "bootstrap": "5000 paired empirical scene resamples, stratified within fixed task; both models share each sampled scene"
    }
  },
  "additional_cf8": {
    "expected": 160,
    "bn_minus_plain": {
      "n": 160,
      "a_successes": 108,
      "b_successes": 117,
      "wins": 19,
      "losses": 28,
      "ties": 113,
      "delta_pp": -5.625,
      "ci95_pp": [
        -13.75,
        2.5
      ],
      "bootstrap": "5000 paired empirical scene resamples, stratified within fixed task; both models share each sampled scene"
    },
    "bn_minus_B0": {
      "n": 160,
      "a_successes": 108,
      "b_successes": 116,
      "wins": 21,
      "losses": 29,
      "ties": 110,
      "delta_pp": -5.0,
      "ci95_pp": [
        -13.125,
        3.125
      ],
      "bootstrap": "5000 paired empirical scene resamples, stratified within fixed task; both models share each sampled scene"
    },
    "plain_minus_B0": {
      "n": 160,
      "a_successes": 117,
      "b_successes": 116,
      "wins": 23,
      "losses": 22,
      "ties": 115,
      "delta_pp": 0.625,
      "ci95_pp": [
        -7.5,
        8.75
      ],
      "bootstrap": "5000 paired empirical scene resamples, stratified within fixed task; both models share each sampled scene"
    }
  },
  "no_cf34": {
    "expected": 680,
    "bn_minus_plain": {
      "n": 622,
      "a_successes": 435,
      "b_successes": 439,
      "wins": 67,
      "losses": 71,
      "ties": 484,
      "delta_pp": -0.6430868167202572,
      "ci95_pp": [
        -4.180064308681672,
        2.733118971061093
      ],
      "bootstrap": "5000 paired empirical scene resamples, stratified within fixed task; both models share each sampled scene"
    },
    "bn_minus_B0": {
      "n": 622,
      "a_successes": 435,
      "b_successes": 461,
      "wins": 47,
      "losses": 73,
      "ties": 502,
      "delta_pp": -4.180064308681672,
      "ci95_pp": [
        -7.556270096463023,
        -0.8038585209003215
      ],
      "bootstrap": "5000 paired empirical scene resamples, stratified within fixed task; both models share each sampled scene"
    },
    "plain_minus_B0": {
      "n": 629,
      "a_successes": 445,
      "b_successes": 466,
      "wins": 50,
      "losses": 71,
      "ties": 508,
      "delta_pp": -3.338632750397456,
      "ci95_pp": [
        -6.677265500794912,
        0.0
      ],
      "bootstrap": "5000 paired empirical scene resamples, stratified within fixed task; both models share each sampled scene"
    }
  },
  "bell_clock": {
    "expected": 40,
    "bn_minus_plain": {
      "n": 40,
      "a_successes": 27,
      "b_successes": 23,
      "wins": 6,
      "losses": 2,
      "ties": 32,
      "delta_pp": 10.0,
      "ci95_pp": [
        -2.5,
        22.5
      ],
      "bootstrap": "5000 paired empirical scene resamples, stratified within fixed task; both models share each sampled scene"
    },
    "bn_minus_B0": {
      "n": 40,
      "a_successes": 27,
      "b_successes": 25,
      "wins": 4,
      "losses": 2,
      "ties": 34,
      "delta_pp": 5.0,
      "ci95_pp": [
        -7.5,
        17.5
      ],
      "bootstrap": "5000 paired empirical scene resamples, stratified within fixed task; both models share each sampled scene"
    },
    "plain_minus_B0": {
      "n": 40,
      "a_successes": 23,
      "b_successes": 25,
      "wins": 4,
      "losses": 6,
      "ties": 30,
      "delta_pp": -5.0,
      "ci95_pp": [
        -20.0,
        10.0
      ],
      "bootstrap": "5000 paired empirical scene resamples, stratified within fixed task; both models share each sampled scene"
    }
  },
  "all50": {
    "expected": 1000,
    "bn_minus_plain": {
      "n": 942,
      "a_successes": 635,
      "b_successes": 649,
      "wins": 110,
      "losses": 124,
      "ties": 708,
      "delta_pp": -1.4861995753715498,
      "ci95_pp": [
        -4.564755838641189,
        1.4861995753715498
      ],
      "bootstrap": "5000 paired empirical scene resamples, stratified within fixed task; both models share each sampled scene"
    },
    "bn_minus_B0": {
      "n": 942,
      "a_successes": 635,
      "b_successes": 666,
      "wins": 95,
      "losses": 126,
      "ties": 721,
      "delta_pp": -3.290870488322718,
      "ci95_pp": [
        -6.369426751592357,
        -0.42462845010615713
      ],
      "bootstrap": "5000 paired empirical scene resamples, stratified within fixed task; both models share each sampled scene"
    },
    "plain_minus_B0": {
      "n": 949,
      "a_successes": 655,
      "b_successes": 671,
      "wins": 100,
      "losses": 116,
      "ties": 733,
      "delta_pp": -1.6859852476290833,
      "ci95_pp": [
        -4.636459430979979,
        1.1591148577449948
      ],
      "bootstrap": "5000 paired empirical scene resamples, stratified within fixed task; both models share each sampled scene"
    }
  }
}
```

confirmation80 comparisons:
```json
{
  "core8": {
    "expected": 640,
    "bn_minus_plain": {
      "n": 0
    },
    "bn_minus_B0": {
      "n": 0
    },
    "plain_minus_B0": {
      "n": 0
    }
  },
  "additional_cf8": {
    "expected": 640,
    "bn_minus_plain": {
      "n": 0
    },
    "bn_minus_B0": {
      "n": 0
    },
    "plain_minus_B0": {
      "n": 0
    }
  },
  "no_cf34": {
    "expected": 2720,
    "bn_minus_plain": {
      "n": 0
    },
    "bn_minus_B0": {
      "n": 0
    },
    "plain_minus_B0": {
      "n": 0
    }
  },
  "bell_clock": {
    "expected": 160,
    "bn_minus_plain": {
      "n": 0
    },
    "bn_minus_B0": {
      "n": 0
    },
    "plain_minus_B0": {
      "n": 0
    }
  },
  "all50": {
    "expected": 4000,
    "bn_minus_plain": {
      "n": 0
    },
    "bn_minus_B0": {
      "n": 0
    },
    "plain_minus_B0": {
      "n": 0
    }
  }
}
```

complete100 comparisons:
```json
{
  "core8": {
    "expected": 800,
    "bn_minus_plain": {
      "n": 160,
      "a_successes": 92,
      "b_successes": 93,
      "wins": 24,
      "losses": 25,
      "ties": 111,
      "delta_pp": -0.625,
      "ci95_pp": [
        -9.375,
        8.125
      ],
      "bootstrap": "5000 paired empirical scene resamples, stratified within fixed task; both models share each sampled scene"
    },
    "bn_minus_B0": {
      "n": 160,
      "a_successes": 92,
      "b_successes": 89,
      "wins": 27,
      "losses": 24,
      "ties": 109,
      "delta_pp": 1.875,
      "ci95_pp": [
        -6.875,
        10.625
      ],
      "bootstrap": "5000 paired empirical scene resamples, stratified within fixed task; both models share each sampled scene"
    },
    "plain_minus_B0": {
      "n": 160,
      "a_successes": 93,
      "b_successes": 89,
      "wins": 27,
      "losses": 23,
      "ties": 110,
      "delta_pp": 2.5,
      "ci95_pp": [
        -6.25,
        11.25
      ],
      "bootstrap": "5000 paired empirical scene resamples, stratified within fixed task; both models share each sampled scene"
    }
  },
  "additional_cf8": {
    "expected": 800,
    "bn_minus_plain": {
      "n": 160,
      "a_successes": 108,
      "b_successes": 117,
      "wins": 19,
      "losses": 28,
      "ties": 113,
      "delta_pp": -5.625,
      "ci95_pp": [
        -13.75,
        2.5
      ],
      "bootstrap": "5000 paired empirical scene resamples, stratified within fixed task; both models share each sampled scene"
    },
    "bn_minus_B0": {
      "n": 160,
      "a_successes": 108,
      "b_successes": 116,
      "wins": 21,
      "losses": 29,
      "ties": 110,
      "delta_pp": -5.0,
      "ci95_pp": [
        -13.125,
        3.125
      ],
      "bootstrap": "5000 paired empirical scene resamples, stratified within fixed task; both models share each sampled scene"
    },
    "plain_minus_B0": {
      "n": 160,
      "a_successes": 117,
      "b_successes": 116,
      "wins": 23,
      "losses": 22,
      "ties": 115,
      "delta_pp": 0.625,
      "ci95_pp": [
        -7.5,
        8.75
      ],
      "bootstrap": "5000 paired empirical scene resamples, stratified within fixed task; both models share each sampled scene"
    }
  },
  "no_cf34": {
    "expected": 3400,
    "bn_minus_plain": {
      "n": 622,
      "a_successes": 435,
      "b_successes": 439,
      "wins": 67,
      "losses": 71,
      "ties": 484,
      "delta_pp": -0.6430868167202572,
      "ci95_pp": [
        -4.180064308681672,
        2.733118971061093
      ],
      "bootstrap": "5000 paired empirical scene resamples, stratified within fixed task; both models share each sampled scene"
    },
    "bn_minus_B0": {
      "n": 622,
      "a_successes": 435,
      "b_successes": 461,
      "wins": 47,
      "losses": 73,
      "ties": 502,
      "delta_pp": -4.180064308681672,
      "ci95_pp": [
        -7.556270096463023,
        -0.8038585209003215
      ],
      "bootstrap": "5000 paired empirical scene resamples, stratified within fixed task; both models share each sampled scene"
    },
    "plain_minus_B0": {
      "n": 629,
      "a_successes": 445,
      "b_successes": 466,
      "wins": 50,
      "losses": 71,
      "ties": 508,
      "delta_pp": -3.338632750397456,
      "ci95_pp": [
        -6.677265500794912,
        0.0
      ],
      "bootstrap": "5000 paired empirical scene resamples, stratified within fixed task; both models share each sampled scene"
    }
  },
  "bell_clock": {
    "expected": 200,
    "bn_minus_plain": {
      "n": 40,
      "a_successes": 27,
      "b_successes": 23,
      "wins": 6,
      "losses": 2,
      "ties": 32,
      "delta_pp": 10.0,
      "ci95_pp": [
        -2.5,
        22.5
      ],
      "bootstrap": "5000 paired empirical scene resamples, stratified within fixed task; both models share each sampled scene"
    },
    "bn_minus_B0": {
      "n": 40,
      "a_successes": 27,
      "b_successes": 25,
      "wins": 4,
      "losses": 2,
      "ties": 34,
      "delta_pp": 5.0,
      "ci95_pp": [
        -7.5,
        17.5
      ],
      "bootstrap": "5000 paired empirical scene resamples, stratified within fixed task; both models share each sampled scene"
    },
    "plain_minus_B0": {
      "n": 40,
      "a_successes": 23,
      "b_successes": 25,
      "wins": 4,
      "losses": 6,
      "ties": 30,
      "delta_pp": -5.0,
      "ci95_pp": [
        -20.0,
        10.0
      ],
      "bootstrap": "5000 paired empirical scene resamples, stratified within fixed task; both models share each sampled scene"
    }
  },
  "all50": {
    "expected": 5000,
    "bn_minus_plain": {
      "n": 942,
      "a_successes": 635,
      "b_successes": 649,
      "wins": 110,
      "losses": 124,
      "ties": 708,
      "delta_pp": -1.4861995753715498,
      "ci95_pp": [
        -4.564755838641189,
        1.4861995753715498
      ],
      "bootstrap": "5000 paired empirical scene resamples, stratified within fixed task; both models share each sampled scene"
    },
    "bn_minus_B0": {
      "n": 942,
      "a_successes": 635,
      "b_successes": 666,
      "wins": 95,
      "losses": 126,
      "ties": 721,
      "delta_pp": -3.290870488322718,
      "ci95_pp": [
        -6.369426751592357,
        -0.42462845010615713
      ],
      "bootstrap": "5000 paired empirical scene resamples, stratified within fixed task; both models share each sampled scene"
    },
    "plain_minus_B0": {
      "n": 949,
      "a_successes": 655,
      "b_successes": 671,
      "wins": 100,
      "losses": 116,
      "ties": 733,
      "delta_pp": -1.6859852476290833,
      "ci95_pp": [
        -4.636459430979979,
        1.1591148577449948
      ],
      "bootstrap": "5000 paired empirical scene resamples, stratified within fixed task; both models share each sampled scene"
    }
  }
}
```

All50 table retained regardless of direction. first20 task/video choices are exploratory; final80 confirms fixed choices. No missing scene scored as failure. Historical machine/batch remains labeled.
