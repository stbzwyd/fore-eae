给师兄看的表格草稿（2026-11-11）

打开 main.pdf；可编辑 LaTeX 为 main.tex 与四个 table_*.tex。
排版沿用给定两包的 booktabs 三线表、表题置顶、分组横线和可缩放表宽。
各 table_*.tex 可直接 \input 到原论文，不依赖原作者的模型名称宏。

五张表：
1. RoboTwin 50任务：公开 π0.5、X-VLA 的官方 clean2clean/clean2random 成绩；
   我们扩大 plain/瓶颈留在单独的同配方区块，待50任务完成后填。
2. LIBERO：π0、OpenVLA-OFT（单suite/统一模型）、官方π0.5，与我们待测两行。
3. LIBERO-Plus：OpenVLA、π0、OpenVLA-OFT，与我们待测两行。
4. 已完成 core160/held160：普通结构与双路结构，五组配方，包含负面结果。
5. 已完成未见CF任务 E0：换手、换物体、抓→推、其他动作、原步骤；两轮噪声分开。

怎么用：
- 外部baseline表回答“与其他方法相比处于什么水平”。
- 同配方plain对照回答“是不是我们的结构带来的提升”。两种都需要。
- 目前可提交真实本地数字的是表4、表5。表1待当前50任务收尾；表2、表3尚无本地结果。
- 不把core160或hard3填到50任务公开榜列里；不把两次评测噪声当两个训练seed。
- 师兄包中的RoboTwin Full（训练包含随机化）与Clean2Random是不同设定。
  本稿外部行取官方clean训练榜，和私稿中82.7/76.8那组不是同一表。
- 公开baseline按原来源训练配方报告；不声称这些模型用过我们的CF数据。
- 当前冻结清单没有改变，本次未开新训练或评测。

编译：./build.sh
服务器本目录 tools/ 中已有Tectonic；没有升级共享训练环境。
交付ZIP不包含编译器；可用现有Tectonic/pdflatex，或直接上传Overleaf编译。
导入Overleaf只需 main.tex 和四个 table_*.tex；不需要 tools/、references/。
统计重生成：python3 generate_tables.py（需要原E目录结果文件）。

来源：RESULTS_DATA.json保存每个本地数字及所读结果文件的SHA。
PUBLIC_BASELINES.json保存外部成绩和来源URL。
SOURCE_MANIFEST.json记录用户提供压缩包的SHA与读取文件。
references/只作本地排版参考，不应上传到公开Git或发给无关第三方。
