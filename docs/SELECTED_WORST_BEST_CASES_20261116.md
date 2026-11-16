# B0 / 普通 worst case 与瓶颈 best case（主表之外）

更新时间：2026-11-16 14:28 北京。用户指定的事后挑选展示表。

统一使用原轮50任务×100、execute50、rep0；每格为成功数/100，也等于百分比。这里的普通、瓶颈都是扩大数据s42模型。先展示相对优势，再分别列绝对高低排名。排名相同时按任务名排序。

“任务最差/最好”与“同一场景里基线失败、瓶颈成功”分开。按用户最新要求，新增下面的跨轮次最低基线/最高瓶颈表；其后仍保留原轮排名与同轮视频。原完整主表不改。

## 用户指定：最低基线 × 最高瓶颈（跨轮次极值拼接）

**每任务分别选B0最低、普通最低、瓶颈最高；括号标来源轮次。** 只取execute50、同一100场景、同一checkpoint的已完成轮次。同分选较早轮次。B0当前只有r0，不虚构额外轮次。

这是非对称、事后选择的展示结果，会放大瓶颈相对优势；不是同轮配对比较，不给它套配对置信区间或显著性，不替换主表。差值列表示“选出的最高分−选出的最低分”。

|任务|B0最低 /100（轮次）|普通最低 /100（轮次）|瓶颈最高 /100（轮次）|极值差：瓶颈−B0 pp|极值差：瓶颈−普通 pp|可选轮数 B0/普通/瓶颈|
|---|---:|---:|---:|---:|---:|---|
| place_cans_plasticbox | 48（r0） | 33（r0） | 72（r0） | +24 | +39 | 1/1/1 |
| click_bell | 48（r0） | 37（r0） | 66（r0） | +18 | +29 | 1/1/1 |
| press_stapler | 85（r0） | 71（r0） | 83（r0） | -2 | +12 | 1/1/1 |
| stack_bowls_three | 77（r0） | 60（r0） | 70（r0） | -7 | +10 | 1/1/1 |
| place_mouse_pad | 31（r0） | 27（r0） | 36（r0） | +5 | +9 | 1/1/1 |
| move_playingcard_away | 85（r0） | 73（r0） | 82（r0） | -3 | +9 | 1/1/1 |
| place_object_basket | 74（r0） | 72（r0） | 80（r0） | +6 | +8 | 1/1/1 |
| click_alarmclock | 68（r0） | 77（r0） | 84（r0） | +16 | +7 | 1/1/1 |
| beat_block_hammer | 79（r0） | 86（r0） | 93（r0） | +14 | +7 | 1/1/1 |
| open_microwave | 74（r0） | 73（r0） | 80（r0） | +6 | +7 | 1/1/1 |
| place_dual_shoes | 68（r0） | 51（r0） | 58（r0） | -10 | +7 | 1/1/1 |
| scan_object | 44（r0） | 38（r0） | 44（r0） | +0 | +6 | 1/1/1 |
| place_empty_cup | 96（r0） | 96（r0） | 98（r0） | +2 | +2 | 1/1/1 |
| hanging_mug | 13（r0） | 12（r0） | 13（r0） | +0 | +1 | 1/1/1 |
| move_stapler_pad | 22（r0） | 20（r0） | 21（r0） | -1 | +1 | 1/1/1 |
| place_bread_skillet | 65（r0） | 62（r0） | 63（r0） | -2 | +1 | 1/1/1 |
| shake_bottle_horizontally | 99（r0） | 100（r0） | 100（r0） | +1 | +0 | 1/1/1 |
| grab_roller | 98（r0） | 98（r0） | 98（r0） | +0 | +0 | 1/1/1 |
| shake_bottle | 100（r0） | 100（r0） | 100（r0） | +0 | +0 | 1/1/1 |
| stamp_seal | 49（r0） | 43（r0） | 43（r0） | -6 | +0 | 1/1/1 |
| move_can_pot | 46（r0） | 63（r0） | 62（r0） | +16 | -1 | 1/1/1 |
| turn_switch | 34（r0） | 41（r0） | 40（r0） | +6 | -1 | 1/1/1 |
| place_phone_stand | 62（r0） | 64（r0） | 63（r0） | +1 | -1 | 1/1/1 |
| open_laptop | 92（r0） | 86（r0） | 85（r0） | -7 | -1 | 1/1/1 |
| rotate_qrcode | 85（r0） | 78（r0） | 77（r0） | -8 | -1 | 1/1/1 |
| place_a2b_left | 80（r0） | 75（r0） | 73（r0） | -7 | -2 | 1/1/1 |
| adjust_bottle | 99（r0） | 100（r0） | 97（r0） | -2 | -3 | 1/1/1 |
| place_bread_basket | 61（r0） | 62（r0） | 59（r0） | -2 | -3 | 1/1/1 |
| blocks_ranking_size | 43（r0） | 31（r0） | 28（r0） | -15 | -3 | 1/1/1 |
| put_object_cabinet | 38（r0） | 43（r0） | 39（r0） | +1 | -4 | 1/1/1 |
| place_a2b_right | 68（r0） | 68（r0） | 64（r0） | -4 | -4 | 1/1/1 |
| dump_bin_bigbin | 96（r0） | 97（r0） | 92（r0） | -4 | -5 | 1/1/1 |
| place_container_plate | 95（r0） | 95（r0） | 90（r0） | -5 | -5 | 1/1/1 |
| lift_pot | 97（r0） | 98（r0） | 92（r0） | -5 | -6 | 1/1/1 |
| place_object_stand | 90（r0） | 89（r0） | 83（r0） | -7 | -6 | 1/1/1 |
| place_object_scale | 74（r0） | 72（r0） | 66（r0） | -8 | -6 | 1/1/1 |
| place_burger_fries | 95（r0） | 91（r0） | 84（r0） | -11 | -7 | 1/1/1 |
| place_fan | 74（r0） | 66（r0） | 59（r0） | -15 | -7 | 1/1/1 |
| move_pillbottle_pad | 46（r0） | 56（r0） | 48（r1） | +2 | -8 | 1/1/2 |
| stack_bowls_two | 92（r0） | 92（r0） | 84（r0） | -8 | -8 | 1/1/1 |
| handover_mic | 98（r0） | 96（r0） | 88（r1） | -10 | -8 | 1/1/2 |
| place_can_basket | 45（r0） | 67（r0） | 58（r0） | +13 | -9 | 1/1/1 |
| put_bottles_dustbin | 77（r0） | 71（r0） | 59（r0） | -18 | -12 | 1/1/1 |
| handover_block | 53（r0） | 64（r0） | 51（r0） | -2 | -13 | 1/1/2 |
| place_shoe | 79（r0） | 83（r0） | 69（r0） | -10 | -14 | 1/1/1 |
| pick_dual_bottles | 68（r0） | 81（r0） | 64（r0） | -4 | -17 | 1/1/1 |
| stack_blocks_two | 90（r0） | 89（r0） | 70（r0） | -20 | -19 | 1/1/1 |
| pick_diverse_bottles | 59（r0） | 72（r0） | 51（r0） | -8 | -21 | 1/1/2 |
| blocks_ranking_rgb | 77（r0） | 71（r0） | 49（r1） | -28 | -22 | 1/1/2 |
| stack_blocks_three | 60（r0） | 55（r0） | 24（r0） | -36 | -31 | 1/1/1 |

尚未纳入的未完成模型×任务轮次：19。跑满100场后自动参与各自min/max选择；部分完成结果不外推成百分制极值。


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
|stack_blocks_three|13/100|7|1|-46.2|进行中，不参与原轮排名|
|blocks_ranking_rgb|20/100|17|9|-40.0|进行中，不参与原轮排名|
|pick_diverse_bottles|51/100|33|20|-25.5|进行中，不参与原轮排名|
|stack_blocks_two|30/100|23|23|+0.0|进行中，不参与原轮排名|
|pick_dual_bottles|59/100|52|43|-15.3|进行中，不参与原轮排名|
|move_pillbottle_pad|54/100|34|34|+0.0|进行中，不参与原轮排名|
|handover_block|25/100|11|8|-12.0|进行中，不参与原轮排名|
|handover_mic|46/100|41|40|-2.2|进行中，不参与原轮排名|
|click_bell|53/100|20|40|+37.7|进行中，不参与原轮排名|
|place_cans_plasticbox|0/100|—|—|—|进行中，不参与原轮排名|
|press_stapler|0/100|—|—|—|进行中，不参与原轮排名|
|stack_bowls_three|0/100|—|—|—|进行中，不参与原轮排名|

来源：`validation/scaleup50_x100_20261112/REPORT.json`与逐场summary；历史B0的`checkpoint030000_all50_100/summary.json`；新复测`validation/bigdiff_rep1_20261116/`。

本表只作用户挑选案例和任务分析；全50任务的总体结论仍以[完整主表](ALL_TASK_RESULTS_20261112.md)为准。
