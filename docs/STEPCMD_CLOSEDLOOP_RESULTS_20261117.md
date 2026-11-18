# 分步命令闭环当前结果

更新 2026-11-18T03:13:59.300176+00:00；完成 740/1500。尚未完成的不是失败。

注意：按铃stepcmd受4cm提前切换伪影影响，不能作模型能力结论；积木stepcmd含切换/命令歧义。瓶子未受已发现的按铃/接触统计错误影响，但差距不能直接定位为空间表征损伤。
主比较为stepcmd内部双路−普通；stepcmd即时重规划、taskcmd固定50动作，跨条件差不作为纯命令效应。

|任务|模型|条件|成功/已完成|计划|平均调用次数|
|---|---|---|---:|---:|---:|
|blocks_ranking_rgb|expanded_plain|taskcmd|13/20|50|17.05|
|blocks_ranking_rgb|expanded_plain|stepcmd|8/50|50|25.38|
|blocks_ranking_rgb|expanded_bn|taskcmd|9/20|50|19.15|
|blocks_ranking_rgb|expanded_bn|stepcmd|4/50|50|26.7|
|blocks_ranking_rgb|B0|taskcmd|16/20|50|13.75|
|blocks_ranking_rgb|B0|stepcmd|0/0|50|None|
|stack_blocks_three|expanded_plain|taskcmd|7/20|50|19.8|
|stack_blocks_three|expanded_plain|stepcmd|12/50|50|25.24|
|stack_blocks_three|expanded_bn|taskcmd|5/20|50|21.3|
|stack_blocks_three|expanded_bn|stepcmd|4/50|50|26.42|
|stack_blocks_three|B0|taskcmd|8/20|50|18.15|
|stack_blocks_three|B0|stepcmd|0/0|50|None|
|pick_diverse_bottles|expanded_plain|taskcmd|11/20|50|5.25|
|pick_diverse_bottles|expanded_plain|stepcmd|29/50|50|5.42|
|pick_diverse_bottles|expanded_bn|taskcmd|7/20|50|6.25|
|pick_diverse_bottles|expanded_bn|stepcmd|17/50|50|6.58|
|pick_diverse_bottles|B0|taskcmd|0/0|50|None|
|pick_diverse_bottles|B0|stepcmd|0/0|50|None|
|pick_dual_bottles|expanded_plain|taskcmd|15/20|50|4.25|
|pick_dual_bottles|expanded_plain|stepcmd|31/50|50|5.42|
|pick_dual_bottles|expanded_bn|taskcmd|12/20|50|5.0|
|pick_dual_bottles|expanded_bn|stepcmd|25/50|50|5.8|
|pick_dual_bottles|B0|taskcmd|0/0|50|None|
|pick_dual_bottles|B0|stepcmd|0/0|50|None|
|click_bell|expanded_plain|taskcmd|13/20|50|4.8|
|click_bell|expanded_plain|stepcmd|0/50|50|10.6|
|click_bell|expanded_bn|taskcmd|14/20|50|4.25|
|click_bell|expanded_bn|stepcmd|1/50|50|10.7|
|click_bell|B0|taskcmd|0/0|50|None|
|click_bell|B0|stepcmd|0/0|50|None|
