# Coverage and IOQ: November11 paired snapshot
2026-11-11T01:45:08.909304+00:00

Core comparisons require same scene/seed/language/execute/noise. Partial E0 panels are labeled partial.

- curveall35 core COMPLETE: [95, 114] / 160, delta +11.88pp; wins/losses (33, 14); CI [3.75, 20.0].
  - beat_block_hammer: [19, 19] / 20; wins/losses (1, 1).
  - blocks_ranking_size: [3, 5] / 20; wins/losses (5, 3).
  - click_alarmclock: [18, 20] / 20; wins/losses (2, 0).
  - click_bell: [7, 16] / 20; wins/losses (9, 0).
  - handover_block: [3, 12] / 20; wins/losses (11, 2).
  - move_can_pot: [18, 17] / 20; wins/losses (1, 2).
  - move_pillbottle_pad: [18, 18] / 20; wins/losses (1, 1).
  - move_stapler_pad: [9, 7] / 20; wins/losses (3, 5).
- small8_s43 core COMPLETE: [110, 114] / 160, delta +2.50pp; wins/losses (22, 18); CI [-5.0, 10.0].
  - beat_block_hammer: [20, 20] / 20; wins/losses (0, 0).
  - blocks_ranking_size: [6, 4] / 20; wins/losses (1, 3).
  - click_alarmclock: [14, 18] / 20; wins/losses (5, 1).
  - click_bell: [9, 18] / 20; wins/losses (10, 1).
  - handover_block: [15, 13] / 20; wins/losses (2, 4).
  - move_can_pot: [19, 18] / 20; wins/losses (1, 2).
  - move_pillbottle_pad: [18, 14] / 20; wins/losses (1, 5).
  - move_stapler_pad: [9, 9] / 20; wins/losses (2, 2).

## curveall35_held8: COMPLETE
['plain', 'bn']
{'0': ['adjust_bottle', 'place_shoe', 'place_object_stand', 'stack_blocks_three', 'stack_bowls_two', 'shake_bottle', 'rotate_qrcode', 'move_playingcard_away'], '1': ['adjust_bottle', 'place_shoe', 'place_object_stand', 'stack_blocks_three', 'stack_bowls_two', 'shake_bottle', 'rotate_qrcode', 'move_playingcard_away']}
- r0 arm: [63, 73] / 73; delta vs first [0.0, 13.7]; CI [[0.0, 0.0], [5.48, 21.92]].
- r0 object: [43, 51] / 78; delta vs first [0.0, 10.26]; CI [[0.0, 0.0], [4.61, 16.05]].
- r0 original_step: [665, 652] / 820; delta vs first [0.0, -1.59]; CI [[0.0, 0.0], [-2.73, -0.48]].
- r0 motion_all: [103, 91] / 300; delta vs first [0.0, -4.0]; CI [[0.0, 0.0], [-8.7, 1.17]].
- r0 push: [95, 88] / 220; delta vs first [0.0, -3.18]; CI [[0.0, 0.0], [-9.09, 3.14]].
- r0 motion_other: [8, 3] / 80; delta vs first [0.0, -6.25]; CI [[0.0, 0.0], [-13.16, 0.0]].
- r0 motion/grasp->push: [95, 88] / 220; delta vs first [0.0, -3.18]; CI [[0.0, 0.0], [-9.09, 3.14]].
- r0 motion/raise->press: [1, 0] / 60; delta vs first [0.0, -1.67]; CI [[0.0, 0.0], [-5.09, 0.0]].
- r0 motion/release->close: [7, 3] / 20; delta vs first [0.0, -20.0]; CI [[0.0, 0.0], [-40.0, 5.0]].
- r1 arm: [63, 73] / 73; delta vs first [0.0, 13.7]; CI [[0.0, 0.0], [5.48, 21.92]].
- r1 object: [43, 51] / 78; delta vs first [0.0, 10.26]; CI [[0.0, 0.0], [4.61, 16.05]].
- r1 original_step: [664, 650] / 820; delta vs first [0.0, -1.71]; CI [[0.0, 0.0], [-2.85, -0.66]].
- r1 motion_all: [107, 91] / 300; delta vs first [0.0, -5.33]; CI [[0.0, 0.0], [-10.17, -0.67]].
- r1 push: [100, 88] / 220; delta vs first [0.0, -5.45]; CI [[0.0, 0.0], [-11.36, 0.45]].
- r1 motion_other: [7, 3] / 80; delta vs first [0.0, -5.0]; CI [[0.0, 0.0], [-11.25, 0.0]].
- r1 motion/grasp->push: [100, 88] / 220; delta vs first [0.0, -5.45]; CI [[0.0, 0.0], [-11.36, 0.45]].
- r1 motion/raise->press: [0, 0] / 60; delta vs first [0.0, 0.0]; CI [[0.0, 0.0], [0.0, 0.0]].
- r1 motion/release->close: [7, 3] / 20; delta vs first [0.0, -20.0]; CI [[0.0, 0.0], [-40.0, 5.0]].

## small8_s43_held8: COMPLETE
['plain', 'bn']
{'0': ['adjust_bottle', 'place_shoe', 'place_object_stand', 'stack_blocks_three', 'stack_bowls_two', 'shake_bottle', 'rotate_qrcode', 'move_playingcard_away'], '1': ['adjust_bottle', 'place_shoe', 'place_object_stand', 'stack_blocks_three', 'stack_bowls_two', 'shake_bottle', 'rotate_qrcode', 'move_playingcard_away']}
- r0 arm: [64, 69] / 73; delta vs first [0.0, 6.85]; CI [[0.0, 0.0], [0.0, 13.7]].
- r0 object: [26, 33] / 78; delta vs first [0.0, 8.97]; CI [[0.0, 0.0], [3.66, 15.86]].
- r0 original_step: [674, 672] / 820; delta vs first [0.0, -0.24]; CI [[0.0, 0.0], [-0.96, 0.46]].
- r0 motion_all: [74, 86] / 300; delta vs first [0.0, 4.0]; CI [[0.0, 0.0], [-0.34, 8.44]].
- r0 push: [74, 86] / 220; delta vs first [0.0, 5.45]; CI [[0.0, 0.0], [-0.47, 11.35]].
- r0 motion_other: [0, 0] / 80; delta vs first [0.0, 0.0]; CI [[0.0, 0.0], [0.0, 0.0]].
- r0 motion/grasp->push: [74, 86] / 220; delta vs first [0.0, 5.45]; CI [[0.0, 0.0], [-0.47, 11.35]].
- r0 motion/raise->press: [0, 0] / 60; delta vs first [0.0, 0.0]; CI [[0.0, 0.0], [0.0, 0.0]].
- r0 motion/release->close: [0, 0] / 20; delta vs first [0.0, 0.0]; CI [[0.0, 0.0], [0.0, 0.0]].
- r1 arm: [64, 70] / 73; delta vs first [0.0, 8.22]; CI [[0.0, 0.0], [1.37, 15.07]].
- r1 object: [26, 33] / 78; delta vs first [0.0, 8.97]; CI [[0.0, 0.0], [2.47, 16.42]].
- r1 original_step: [674, 670] / 820; delta vs first [0.0, -0.49]; CI [[0.0, 0.0], [-1.3, 0.26]].
- r1 motion_all: [70, 77] / 300; delta vs first [0.0, 2.33]; CI [[0.0, 0.0], [-2.53, 6.67]].
- r1 push: [70, 77] / 220; delta vs first [0.0, 3.18]; CI [[0.0, 0.0], [-3.37, 9.09]].
- r1 motion_other: [0, 0] / 80; delta vs first [0.0, 0.0]; CI [[0.0, 0.0], [0.0, 0.0]].
- r1 motion/grasp->push: [70, 77] / 220; delta vs first [0.0, 3.18]; CI [[0.0, 0.0], [-3.37, 9.09]].
- r1 motion/raise->press: [0, 0] / 60; delta vs first [0.0, 0.0]; CI [[0.0, 0.0], [0.0, 0.0]].
- r1 motion/release->close: [0, 0] / 20; delta vs first [0.0, 0.0]; CI [[0.0, 0.0], [0.0, 0.0]].

## IOQ_added8: PARTIAL
['P9000', 'bn9000', 'ioq_20261109_bn32_s42']
{'0': ['blocks_ranking_rgb', 'handover_mic', 'place_mouse_pad', 'place_object_basket', 'place_container_plate', 'place_can_basket'], '1': ['blocks_ranking_rgb', 'handover_mic', 'place_mouse_pad', 'place_object_basket', 'place_container_plate', 'place_can_basket']}
- r0 arm: [32, 26, 22] / 59; delta vs first [0.0, -10.17, -16.95]; CI [[0.0, 0.0], [-18.33, -3.33], [-29.82, -3.51]].
- r0 object: [35, 30, 19] / 78; delta vs first [0.0, -6.41, -20.51]; CI [[0.0, 0.0], [-16.18, 4.0], [-30.77, -10.67]].
- r0 original_step: [677, 679, 672] / 710; delta vs first [0.0, 0.28, -0.7]; CI [[0.0, 0.0], [-0.69, 1.23], [-1.8, 0.43]].
- r0 motion_all: [49, 54, 20] / 326; delta vs first [0.0, 1.53, -8.9]; CI [[0.0, 0.0], [-2.45, 5.68], [-12.75, -4.82]].
- r0 push: [49, 54, 18] / 220; delta vs first [0.0, 2.27, -14.09]; CI [[0.0, 0.0], [-3.62, 8.34], [-19.82, -8.18]].
- r0 motion_other: [0, 0, 2] / 106; delta vs first [0.0, 0.0, 1.89]; CI [[0.0, 0.0], [0.0, 0.0], [0.0, 4.76]].
- r0 motion/grasp->push: [49, 54, 18] / 220; delta vs first [0.0, 2.27, -14.09]; CI [[0.0, 0.0], [-3.62, 8.34], [-19.82, -8.18]].
- r0 motion/raise->press: [0, 0, 2] / 46; delta vs first [0.0, 0.0, 4.35]; CI [[0.0, 0.0], [0.0, 0.0], [0.0, 11.11]].
- r0 motion/release->close: [0, 0, 0] / 60; delta vs first [0.0, 0.0, 0.0]; CI [[0.0, 0.0], [0.0, 0.0], [0.0, 0.0]].
- r1 arm: [31, 26, 21] / 59; delta vs first [0.0, -8.47, -16.95]; CI [[0.0, 0.0], [-16.95, 0.0], [-29.31, -4.92]].
- r1 object: [36, 31, 23] / 78; delta vs first [0.0, -6.41, -16.67]; CI [[0.0, 0.0], [-16.42, 4.05], [-27.54, -5.88]].
- r1 original_step: [683, 688, 676] / 710; delta vs first [0.0, 0.7, -0.99]; CI [[0.0, 0.0], [-0.4, 1.66], [-1.97, 0.0]].
- r1 motion_all: [49, 58, 26] / 326; delta vs first [0.0, 2.76, -7.06]; CI [[0.0, 0.0], [-0.94, 6.92], [-10.67, -3.5]].
- r1 push: [49, 58, 23] / 220; delta vs first [0.0, 4.09, -11.82]; CI [[0.0, 0.0], [-1.39, 10.28], [-17.16, -6.54]].
- r1 motion_other: [0, 0, 3] / 106; delta vs first [0.0, 0.0, 2.83]; CI [[0.0, 0.0], [0.0, 0.0], [0.0, 6.42]].
- r1 motion/grasp->push: [49, 58, 23] / 220; delta vs first [0.0, 4.09, -11.82]; CI [[0.0, 0.0], [-1.39, 10.28], [-17.16, -6.54]].
- r1 motion/raise->press: [0, 0, 3] / 46; delta vs first [0.0, 0.0, 6.52]; CI [[0.0, 0.0], [0.0, 0.0], [0.0, 14.29]].
- r1 motion/release->close: [0, 0, 0] / 60; delta vs first [0.0, 0.0, 0.0]; CI [[0.0, 0.0], [0.0, 0.0], [0.0, 0.0]].
