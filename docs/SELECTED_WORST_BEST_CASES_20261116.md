# B0 / 普通 worst case 与瓶颈 best case（主表之外）

更新时间：2026-11-16 12:50 北京。用户指定的事后挑选展示表。

统一使用原轮50任务×100、execute50、rep0；每格为成功数/100，也等于百分比。这里的普通、瓶颈都是扩大数据s42模型。先展示相对优势，再分别列绝对高低排名。排名相同时按任务名排序。

“任务最差/最好”与“同一场景里基线失败、瓶颈成功”分开。没有把不同重复轮次的最低B0/普通分数与最高瓶颈分数拼成一轮。原完整主表不改。

## 相对两种基线都有优势的瓶颈任务

|任务|B0 /100|普通 /100|瓶颈 /100|瓶颈−B0 pp|瓶颈−普通 pp|
|---|---:|---:|---:|---:|---:|
|place_cans_plasticbox|48|33|72|+24|+39|
|click_bell|48|37|66|+18|+29|
|beat_block_hammer|79|86|93|+14|+7|
|click_alarmclock|68|77|84|+16|+7|
|open_microwave|74|73|80|+6|+7|
|place_object_basket|74|72|80|+6|+8|
|place_mouse_pad|31|27|36|+5|+9|
|place_empty_cup|96|96|98|+2|+2|

## B0成功率最低的8个任务

|任务|B0 /100|普通 /100|瓶颈 /100|瓶颈−B0 pp|瓶颈−普通 pp|
|---|---:|---:|---:|---:|---:|
|hanging_mug|13|12|13|+0|+1|
|move_stapler_pad|22|20|21|-1|+1|
|place_mouse_pad|31|27|36|+5|+9|
|turn_switch|34|41|40|+6|-1|
|put_object_cabinet|38|43|39|+1|-4|
|blocks_ranking_size|43|31|28|-15|-3|
|scan_object|44|38|44|+0|+6|
|place_can_basket|45|67|58|+13|-9|

## 普通结构成功率最低的8个任务

|任务|B0 /100|普通 /100|瓶颈 /100|瓶颈−B0 pp|瓶颈−普通 pp|
|---|---:|---:|---:|---:|---:|
|hanging_mug|13|12|13|+0|+1|
|move_stapler_pad|22|20|21|-1|+1|
|place_mouse_pad|31|27|36|+5|+9|
|blocks_ranking_size|43|31|28|-15|-3|
|place_cans_plasticbox|48|33|72|+24|+39|
|click_bell|48|37|66|+18|+29|
|scan_object|44|38|44|+0|+6|
|turn_switch|34|41|40|+6|-1|

## 瓶颈绝对成功率最高的8个任务

|任务|B0 /100|普通 /100|瓶颈 /100|瓶颈−B0 pp|瓶颈−普通 pp|
|---|---:|---:|---:|---:|---:|
|shake_bottle|100|100|100|+0|+0|
|shake_bottle_horizontally|99|100|100|+1|+0|
|grab_roller|98|98|98|+0|+0|
|place_empty_cup|96|96|98|+2|+2|
|adjust_bottle|99|100|97|-2|-3|
|beat_block_hammer|79|86|93|+14|+7|
|dump_bin_bigbin|96|97|92|-4|-5|
|lift_pot|97|98|92|-5|-6|

绝对高分可能只是三模型都能做好的简单任务；展示结构差异优先看第一张表及下面同场景三模型视频。

## 同场景三模型：B0失败、普通失败、瓶颈成功

全50任务原轮共找到 **236 个**此类结果标签候选。以下按第一张表的任务顺序，每任务取episode最小的前2个；不是按肉眼视频观感排名，动作失败原因尚未逐条盲审。完整候选及结果来源保存在JSON。

|任务 / episode / seed|B0|普通|瓶颈|B0视频|普通视频|瓶颈视频|
|---|---|---|---|---|---|---|
|place_cans_plasticbox / 001 / 100001|失败|失败|成功|[视频](/data/yandong.wang/workspace/fore/v2/runs/20261019_pi05_control_confirmation/evaluation/checkpoint030000_all50_100/official_episodes/place_cans_plasticbox/episode001/evaluation.mp4)|[视频](/data/yandong.wang/workspace/fore/v2/runs/20261020_eae/validation/scaleup50_reuse_20261110/results/expanded_plain/place_cans_plasticbox/episodes/place_cans_plasticbox/episode001/evaluation.mp4)|[视频](/data/yandong.wang/workspace/fore/v2/runs/20261020_eae/validation/scaleup50_reuse_20261110/results/expanded_bn/place_cans_plasticbox/episodes/place_cans_plasticbox/episode001/evaluation.mp4)|
|place_cans_plasticbox / 011 / 100011|失败|失败|成功|[视频](/data/yandong.wang/workspace/fore/v2/runs/20261019_pi05_control_confirmation/evaluation/checkpoint030000_all50_100/official_episodes/place_cans_plasticbox/episode011/evaluation.mp4)|[视频](/data/yandong.wang/workspace/fore/v2/runs/20261020_eae/validation/scaleup50_reuse_20261110/results/expanded_plain/place_cans_plasticbox/episodes/place_cans_plasticbox/episode011/evaluation.mp4)|[视频](/data/yandong.wang/workspace/fore/v2/runs/20261020_eae/validation/scaleup50_reuse_20261110/results/expanded_bn/place_cans_plasticbox/episodes/place_cans_plasticbox/episode011/evaluation.mp4)|
|click_bell / 024 / 100024|失败|失败|成功|[视频](/data/yandong.wang/workspace/fore/v2/runs/20261019_pi05_control_confirmation/evaluation/checkpoint030000_all50_100/official_episodes/click_bell/episode024/evaluation.mp4)|[视频](/data/yandong.wang/workspace/fore/v2/runs/20261020_eae/validation/scaleup50_x100_20261112/results/expanded_plain/click_bell/confirm80/episodes/click_bell/episode024/evaluation.mp4)|[视频](/data/yandong.wang/workspace/fore/v2/runs/20261020_eae/validation/scaleup50_x100_20261112/results/expanded_bn/click_bell/confirm80/episodes/click_bell/episode024/evaluation.mp4)|
|click_bell / 028 / 100028|失败|失败|成功|[视频](/data/yandong.wang/workspace/fore/v2/runs/20261019_pi05_control_confirmation/evaluation/checkpoint030000_all50_100/official_episodes/click_bell/episode028/evaluation.mp4)|[视频](/data/yandong.wang/workspace/fore/v2/runs/20261020_eae/validation/scaleup50_x100_20261112/results/expanded_plain/click_bell/confirm80/episodes/click_bell/episode028/evaluation.mp4)|[视频](/data/yandong.wang/workspace/fore/v2/runs/20261020_eae/validation/scaleup50_x100_20261112/results/expanded_bn/click_bell/confirm80/episodes/click_bell/episode028/evaluation.mp4)|
|beat_block_hammer / 014 / 100023|失败|失败|成功|[视频](/data/yandong.wang/workspace/fore/v2/runs/20261019_pi05_control_confirmation/evaluation/checkpoint030000_all50_100/official_episodes/beat_block_hammer/episode014/evaluation.mp4)|[视频](/data/yandong.wang/workspace/fore/v2/runs/20261020_eae/validation/scaleup50_reuse_20261110/results/expanded_plain/beat_block_hammer/episodes/beat_block_hammer/episode014/evaluation.mp4)|[视频](/data/yandong.wang/workspace/fore/v2/runs/20261020_eae/validation/scaleup50_reuse_20261110/results/expanded_bn/beat_block_hammer/episodes/beat_block_hammer/episode014/evaluation.mp4)|
|beat_block_hammer / 054 / 100075|失败|失败|成功|[视频](/data/yandong.wang/workspace/fore/v2/runs/20261019_pi05_control_confirmation/evaluation/checkpoint030000_all50_100/official_episodes/beat_block_hammer/episode054/evaluation.mp4)|[视频](/data/yandong.wang/workspace/fore/v2/runs/20261020_eae/validation/scaleup50_x100_20261112/results/expanded_plain/beat_block_hammer/confirm80/episodes/beat_block_hammer/episode054/evaluation.mp4)|[视频](/data/yandong.wang/workspace/fore/v2/runs/20261020_eae/validation/scaleup50_x100_20261112/results/expanded_bn/beat_block_hammer/confirm80/episodes/beat_block_hammer/episode054/evaluation.mp4)|
|click_alarmclock / 004 / 100007|失败|失败|成功|[视频](/data/yandong.wang/workspace/fore/v2/runs/20261019_pi05_control_confirmation/evaluation/checkpoint030000_all50_100/official_episodes/click_alarmclock/episode004/evaluation.mp4)|[视频](/data/yandong.wang/workspace/fore/v2/runs/20261020_eae/validation/scaleup50_reuse_20261110/results/expanded_plain/click_alarmclock/episodes/click_alarmclock/episode004/evaluation.mp4)|[视频](/data/yandong.wang/workspace/fore/v2/runs/20261020_eae/validation/scaleup50_reuse_20261110/results/expanded_bn/click_alarmclock/episodes/click_alarmclock/episode004/evaluation.mp4)|
|click_alarmclock / 011 / 100014|失败|失败|成功|[视频](/data/yandong.wang/workspace/fore/v2/runs/20261019_pi05_control_confirmation/evaluation/checkpoint030000_all50_100/official_episodes/click_alarmclock/episode011/evaluation.mp4)|[视频](/data/yandong.wang/workspace/fore/v2/runs/20261020_eae/validation/scaleup50_reuse_20261110/results/expanded_plain/click_alarmclock/episodes/click_alarmclock/episode011/evaluation.mp4)|[视频](/data/yandong.wang/workspace/fore/v2/runs/20261020_eae/validation/scaleup50_reuse_20261110/results/expanded_bn/click_alarmclock/episodes/click_alarmclock/episode011/evaluation.mp4)|
|open_microwave / 005 / 100010|失败|失败|成功|[视频](/data/yandong.wang/workspace/fore/v2/runs/20261019_pi05_control_confirmation/evaluation/checkpoint030000_all50_100/official_episodes/open_microwave/episode005/evaluation.mp4)|[视频](/data/yandong.wang/workspace/fore/v2/runs/20261020_eae/validation/scaleup50_reuse_20261110/results/expanded_plain/open_microwave/episodes/open_microwave/episode005/evaluation.mp4)|[视频](/data/yandong.wang/workspace/fore/v2/runs/20261020_eae/validation/scaleup50_reuse_20261110/results/expanded_bn/open_microwave/episodes/open_microwave/episode005/evaluation.mp4)|
|open_microwave / 013 / 100020|失败|失败|成功|[视频](/data/yandong.wang/workspace/fore/v2/runs/20261019_pi05_control_confirmation/evaluation/checkpoint030000_all50_100/official_episodes/open_microwave/episode013/evaluation.mp4)|[视频](/data/yandong.wang/workspace/fore/v2/runs/20261020_eae/validation/scaleup50_reuse_20261110/results/expanded_plain/open_microwave/episodes/open_microwave/episode013/evaluation.mp4)|[视频](/data/yandong.wang/workspace/fore/v2/runs/20261020_eae/validation/scaleup50_reuse_20261110/results/expanded_bn/open_microwave/episodes/open_microwave/episode013/evaluation.mp4)|
|place_object_basket / 032 / 100045|失败|失败|成功|[视频](/data/yandong.wang/workspace/fore/v2/runs/20261019_pi05_control_confirmation/evaluation/checkpoint030000_all50_100/official_episodes/place_object_basket/episode032/evaluation.mp4)|[视频](/data/yandong.wang/workspace/fore/v2/runs/20261020_eae/validation/scaleup50_x100_20261112/results/expanded_plain/place_object_basket/confirm80/episodes/place_object_basket/episode032/evaluation.mp4)|[视频](/data/yandong.wang/workspace/fore/v2/runs/20261020_eae/validation/scaleup50_x100_20261112/results/expanded_bn/place_object_basket/confirm80/episodes/place_object_basket/episode032/evaluation.mp4)|
|place_object_basket / 039 / 100059|失败|失败|成功|[视频](/data/yandong.wang/workspace/fore/v2/runs/20261019_pi05_control_confirmation/evaluation/checkpoint030000_all50_100/official_episodes/place_object_basket/episode039/evaluation.mp4)|[视频](/data/yandong.wang/workspace/fore/v2/runs/20261020_eae/validation/scaleup50_x100_20261112/results/expanded_plain/place_object_basket/confirm80/episodes/place_object_basket/episode039/evaluation.mp4)|[视频](/data/yandong.wang/workspace/fore/v2/runs/20261020_eae/validation/scaleup50_x100_20261112/results/expanded_bn/place_object_basket/confirm80/episodes/place_object_basket/episode039/evaluation.mp4)|
|place_mouse_pad / 000 / 100000|失败|失败|成功|[视频](/data/yandong.wang/workspace/fore/v2/runs/20261019_pi05_control_confirmation/evaluation/checkpoint030000_all50_100/official_episodes/place_mouse_pad/episode000/evaluation.mp4)|[视频](/data/yandong.wang/workspace/fore/v2/runs/20261020_eae/validation/scaleup50_reuse_20261110/results/expanded_plain/place_mouse_pad/episodes/place_mouse_pad/episode000/evaluation.mp4)|[视频](/data/yandong.wang/workspace/fore/v2/runs/20261020_eae/validation/scaleup50_reuse_20261110/results/expanded_bn/place_mouse_pad/episodes/place_mouse_pad/episode000/evaluation.mp4)|
|place_mouse_pad / 013 / 100013|失败|失败|成功|[视频](/data/yandong.wang/workspace/fore/v2/runs/20261019_pi05_control_confirmation/evaluation/checkpoint030000_all50_100/official_episodes/place_mouse_pad/episode013/evaluation.mp4)|[视频](/data/yandong.wang/workspace/fore/v2/runs/20261020_eae/validation/scaleup50_reuse_20261110/results/expanded_plain/place_mouse_pad/episodes/place_mouse_pad/episode013/evaluation.mp4)|[视频](/data/yandong.wang/workspace/fore/v2/runs/20261020_eae/validation/scaleup50_reuse_20261110/results/expanded_bn/place_mouse_pad/episodes/place_mouse_pad/episode013/evaluation.mp4)|
|place_empty_cup / 082 / 100093|失败|失败|成功|[视频](/data/yandong.wang/workspace/fore/v2/runs/20261019_pi05_control_confirmation/evaluation/checkpoint030000_all50_100/official_episodes/place_empty_cup/episode082/evaluation.mp4)|[视频](/data/yandong.wang/workspace/fore/v2/runs/20261020_eae/validation/scaleup50_x100_20261112/results/expanded_plain/place_empty_cup/confirm80/episodes/place_empty_cup/episode082/evaluation.mp4)|[视频](/data/yandong.wang/workspace/fore/v2/runs/20261020_eae/validation/scaleup50_x100_20261112/results/expanded_bn/place_empty_cup/confirm80/episodes/place_empty_cup/episode082/evaluation.mp4)|

## 新rep1复测：独立列出，不挑最高轮次

B0没有跑rep1，不填成0、不混用原轮冒充同噪声结果。正在运行的普通/瓶颈只按双方共同完成场景计分。

|任务|双方共同完成|普通成功|瓶颈成功|瓶颈−普通 pp|状态|
|---|---:|---:|---:|---:|---|
|stack_blocks_three|4/100|2|1|-25.0|进行中，不参与原轮排名|
|blocks_ranking_rgb|6/100|6|2|-66.7|进行中，不参与原轮排名|
|pick_diverse_bottles|13/100|7|3|-30.8|进行中，不参与原轮排名|
|stack_blocks_two|8/100|6|6|+0.0|进行中，不参与原轮排名|
|pick_dual_bottles|13/100|9|6|-23.1|进行中，不参与原轮排名|
|move_pillbottle_pad|15/100|11|11|+0.0|进行中，不参与原轮排名|
|handover_block|8/100|5|2|-37.5|进行中，不参与原轮排名|
|handover_mic|12/100|11|11|+0.0|进行中，不参与原轮排名|
|click_bell|14/100|5|9|+28.6|进行中，不参与原轮排名|
|place_cans_plasticbox|0/100|—|—|—|进行中，不参与原轮排名|
|press_stapler|0/100|—|—|—|进行中，不参与原轮排名|
|stack_bowls_three|0/100|—|—|—|进行中，不参与原轮排名|

来源：`validation/scaleup50_x100_20261112/REPORT.json`与逐场summary；历史B0的`checkpoint030000_all50_100/summary.json`；新复测`validation/bigdiff_rep1_20261116/`。

本表只作用户挑选案例和任务分析；全50任务的总体结论仍以[完整主表](ALL_TASK_RESULTS_20261112.md)为准。
