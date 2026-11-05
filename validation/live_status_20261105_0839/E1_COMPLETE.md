# 瓶颈s43整任务完成

同机H20-4、同批160场，缺失不补零。

| 模型 | 成功 | 相对FM | 配对95%CI | 赢/输 | p |
|---|---:|---:|---:|---:|---:|
| bnsdev_20261104_bns43_fm42_e1_r0 | 106/160 | +0.000pp | [+0.00, +0.00]pp | 0/0 | 1.00000 |
| bnsdev_20261104_bns43_control42_e1_r0 | 99/160 | -4.375pp | [-13.12, +5.00]pp | 23/30 | 0.41010 |
| bnsdev_20261104_bns43_control43_e1_r0 | 89/160 | -10.625pp | [-20.00, -1.25]pp | 21/38 | 0.03634 |

s43的-10.625pp超过原先5pp保持线；不改变E0两个seed上跟随提升的观测。P同配方plain控制继续训练，用来厘清结构与训练配方作用。

逐任务成功：
- beat_block_hammer: 18, 17, 16 / 20
- blocks_ranking_size: 9, 7, 2 / 20
- click_alarmclock: 14, 18, 19 / 20
- click_bell: 8, 13, 12 / 20
- handover_block: 15, 9, 8 / 20
- move_can_pot: 14, 14, 14 / 20
- move_pillbottle_pad: 18, 15, 13 / 20
- move_stapler_pad: 10, 6, 5 / 20
