# Hard 积木大小排序：同场景对照录像

原始评测关闭video，没有现场MP4；本目录用原始trajectory.npz的命令在相同demo_randomized场景回放录像，不调用模型，不修改原评测统计。

- scene seed：620100000，episode000。
- B0原结果：成功，903条控制命令。
- 瓶颈s42原结果：失败，1200条控制命令达到上限。
- 视频落点：scene000_b0_success/evaluation.mp4、scene000_bottleneck42_failure/evaluation.mp4。
- 每条旁边的replay_result.json记录原/回放成功判定是否一致、命令数、末态关节差值与原动作SHA。未有该文件时表示录像尚未完成；回放若不一致须注明，不能当原始现场录像。

原始来源：validation/hard3_20261105/a100_runtime/results/hard3_20261105_blocks_ranking_size_{b0,bottleneck42}_e1r0_a100/blocks_ranking_size/episode000。

两条录像均已完成，可播放；成功判定和原记录一致，末态手臂关节最大差值均为0。视频不提交Git，回放代码、来源与验收信息入库。
