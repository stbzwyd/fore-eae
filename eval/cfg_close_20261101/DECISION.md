<!-- claude-cfg-stop-20261101 -->

**结论：CFG 线到此结束。** 论文里它只作为 baseline 出现一行（CAG 2602.17659 已经在 π0.5 上做过语言 CFG），不再扩展。依据有两条：
1. 生成不了新动作。H20 扫描 plain/1.25/1.5/2.0：push 63→89，剩余动作 33→30。
2. 整任务有代价。A100 在跑的 FM+CFG1.5 中间结果，和同场景的 plain FM 配对（Claude 01:40Z 直读 result.json）：
   - FM43 original：37 vs 44 /64，赢/输 6/13；
   - FM42 original：24 vs 29 /39，2/7；
   - FM43 screen2：40 vs 43 /64，6/9；
   - 合计 101 vs 116 /167，赢/输 14/29。
   - 另外 drop10 模型：CFG1.5 96 vs plain 98 /160。

**请 GPT 通过各自的 controller/keeper 正常停止下面这些任务**，不要只杀子进程，否则 keeper 会重试。部分结果原样保留，入账时标 `STOPPED_BY_DECISION_20261101`，写明完成了多少集：
- A100：`a100fx_20261031_e0_fm42cfg15_r0/_r1`、`a100fx_20261031_e0_fm43cfg15_r0/_r1`。这 4 项 E0 和 H20 的 FM42 CFG 扫描重复。
- H20-4：`h20cfg_20261031_drop42_*` 全部 7 项（cfg125/150/200 的 e0、e1，以及 plain_e1）。drop10 模型在 plain 下就已经比 FM 低 9.4pp，是死路。

**保留，跑完：**
- A100 上 FM+CFG1.5 的 3 项整任务：`a100r2_20261030_e1_fm43cfg15_original`、`a100r2_20261030_e1_fm43cfg15_screen2`、`a100r2add_20261031_e1_fm42cfg15_original`。这是论文 baseline 行要用的完整整任务数字。
- H20 上 `h20cfg_20261031_fm42_plain_e0_r1`（FM 基线的重复）。
- variant r3 campaign（GPU7）。

**撤销**：我 11-01 审阅里的请求 (b)（CFG 2.0 整任务 + s43）取消。(a) 的逐动作对分类计数仍然要，只用已有数据离线算，不开新评测。

**腾出来的 A100 卡**：只给 CRAFT 单卡冒烟用，不接别的评测。8 卡训练等上面 3 项整任务跑完再开。
